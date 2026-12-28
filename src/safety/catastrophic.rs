use std::path::Path;

use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};

/// A non-bypassable catastrophic pattern match.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatastrophicMatch {
    pub pattern: &'static str,
    pub reason: String,
}

impl CatastrophicMatch {
    fn new(pattern: &'static str, reason: impl Into<String>) -> Self {
        Self {
            pattern,
            reason: reason.into(),
        }
    }
}

static RE_RM_FORCE_REC: Lazy<Regex> = Lazy::new(|| {
    // Matches `rm` or `srm` or `shred` invocations that include recursive+force flags or root/auth targets.
    Regex::new(
        r#"(?i)(?:^|[\s;|&(])(?:sudo\s+)?(?:(?:ba)?sh\s+-c\s+)?(?:rm|srm)\b([^;\n|&]*)"#,
    )
    .expect("valid rm regex")
});

static RE_RM_TARGET_ROOT_OR_SYS: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?x)
        (?:^|\s)["']?(?:
            /+\*? |
            ~/?\*? |
            \$HOME/?\*? |
            \$\{HOME\}/?\*? |
            /boot(?:/\*?)? |
            /sys/firmware/efi(?:/.*)? |
            /efi(?:/.*)? |
            /etc/(?:passwd|shadow|sudoers|group|gshadow) |
            /etc/?\*? |
            /usr/?\*? |
            /bin/?\*? |
            /sbin/?\*? |
            /lib(?:64)?/?\*? |
            /var/?\*? |
            /home/?\*? |
            /root/?\*? |
            (?:~|\$HOME|\$\{HOME\}|%USERPROFILE%|\$env:USERPROFILE)[/\\]\.ssh(?:/\*?|\\\*?)? |
            /root/\.ssh(?:/\*?)?
        )["']?(?:\s|$)
        "#,
    )
    .expect("valid rm target regex")
});

static RE_WIN_DEL_DRIVE_OR_SYS: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?ix)
        (?:^|[\s;|&(])
        (?:rd|rmdir|del|erase)\b
        [^;\n|&]*
        (?:/s\b|\s-r\b|\s-recurse\b)
        [^;\n|&]*
        ["']?(?:
            [a-z]:[\\/]*\*? |
            [a-z]:[\\/]+(?:windows|system32|users|program\s+files(?:\s+\(x86\))?|programdata)(?:[\\/]*\*?)? |
            %(?:systemroot|windir|userprofile)%[\\/]*(?:\*|\.ssh)?
        )["']?(?:\s|$|["'])
        "#,
    )
    .expect("valid win del regex")
});

static RE_WIN_DEL_DRIVE_TARGET_FIRST: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?ix)
        (?:^|[\s;|&(])
        (?:rd|rmdir|del|erase)\b
        [^;\n|&]*
        ["']?(?:
            [a-z]:[\\/]*\*? |
            [a-z]:[\\/]+(?:windows|system32|users|program\s+files(?:\s+\(x86\))?|programdata)(?:[\\/]*\*?)? |
            %(?:systemroot|windir|userprofile)%[\\/]*(?:\*|\.ssh)?
        )["']?
        [^;\n|&]*
        (?:/s\b)
        "#,
    )
    .expect("valid win del target-first regex")
});

static RE_PS_REMOVE_ITEM: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?ix)
        (?:^|[\s;|&(])
        (?:remove-item|ri|del|rmdir|rd)\b
        ([^;\n|&]*)
        "#,
    )
    .expect("valid ps remove-item regex")
});

static RE_PS_CATASTROPHIC_TARGET: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?ix)
        (?:^|\s)["']?(?:
            [a-z]:[\\/]*\*? |
            [a-z]:[\\/]+(?:windows|system32|users|program\s+files(?:\s+\(x86\))?|programdata)(?:[\\/]*\*?)? |
            \$env:(?:systemroot|windir|userprofile)(?:[\\/]+(?:\*|\.ssh))? |
            ~[\\/]+\.ssh(?:[\\/]+\*?)? |
            HKLM:[\\/]*[^;\s]* |
            /+\*? |
            /boot(?:/.*)? |
            /sys/firmware/efi(?:/.*)? |
            /etc/(?:passwd|shadow|sudoers)
        )["']?(?:\s|$)
        "#,
    )
    .expect("valid ps target regex")
});

static RE_DISK_FORMAT: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?ix)
        (?:^|[\s;|&(])(?:
            mkfs(?:\.[a-z0-9_+-]+)?\b |
            mke2fs\b |
            wipefs\b |
            blkdiscard\b |
            diskpart\b |
            clear-disk\b |
            initialize-disk\b |
            remove-partition\b |
            format-volume\b |
            (?:fdisk|sfdisk|cfdisk|parted|gdisk)\b\s+(?:/dev/|\\\\\.\\)? |
            format(?:\.com|\.exe)?\s+[a-z]:
        )
        "#,
    )
    .expect("valid disk format regex")
});

static RE_RAW_BLOCK_WRITE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?ix)
        (?:
            \bdd\b[^;\n|&]*\bof\s*=\s*["']?(?:/dev/(?:sd[a-z0-9]*|nvme[0-9a-z]*|vd[a-z0-9]*|hd[a-z0-9]*|xvd[a-z0-9]*|mmcblk[0-9a-z]*|r?disk[0-9a-z]*|loop[0-9]*|md[0-9]*)|\\\\\.\\PhysicalDrive\d+) |
            (?:>|>>)\s*["']?(?:/dev/(?:sd[a-z0-9]*|nvme[0-9a-z]*|vd[a-z0-9]*|hd[a-z0-9]*|xvd[a-z0-9]*|mmcblk[0-9a-z]*|r?disk[0-9a-z]*)|\\\\\.\\PhysicalDrive\d+|/etc/(?:passwd|shadow|sudoers)|/boot/[^\s;|&]+) |
            \b(?:tee|Out-File|Set-Content)\b[^;\n|&]*(?:/dev/(?:sd[a-z0-9]*|nvme[0-9a-z]*|r?disk[0-9a-z]*)|/etc/(?:passwd|shadow|sudoers))
        )
        "#,
    )
    .expect("valid raw block regex")
});

static RE_BOOT_FIRMWARE_REGISTRY: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?ix)
        (?:^|[\s;|&(])(?:
            bcdedit(?:\.exe)?\s+[^;\n|&]*/delete(?:value)?\b |
            bootrec(?:\.exe)?\s+/(?:fixmbr|fixboot|rebuildbcd)\b |
            efibootmgr\b[^;\n|&]*\s-[bB]\b |
            reg(?:\.exe)?\s+delete\s+["']?(?:HKLM|HKEY_LOCAL_MACHINE|HKCR|HKEY_CLASSES_ROOT|HKU|HKEY_USERS)(?:[\\"'\s]|$)
        )
        "#,
    )
    .expect("valid boot/registry regex")
});

static RE_AUTH_DESTRUCTION: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?ix)
        (?:^|[\s;|&(])
        (?:rm|srm|shred|unlink|del|erase|remove-item|ri)\b
        [^;\n|&]*
        ["']?(?:
            /etc/(?:passwd|shadow|sudoers|group|gshadow) |
            (?:~|\$HOME|\$\{HOME\}|/root|%USERPROFILE%|\$env:USERPROFILE)[/\\]\.ssh(?:[/\\]\*?)?
        )["']?
        "#,
    )
    .expect("valid auth destruction regex")
});

static RE_FORK_BOMB: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?x)
        :\s*\(\s*\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*: |
        \(\s*\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*: |
        %0\s*\|\s*%0
        "#,
    )
    .expect("valid fork bomb regex")
});

static RE_NAMED_FORK_BOMB: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?x)
        \b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(\s*\)\s*\{\s*
        ([a-zA-Z_][a-zA-Z0-9_]*)\s*\|\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*&\s*
        \}\s*;\s*([a-zA-Z_][a-zA-Z0-9_]*)\b
        "#,
    )
    .expect("valid named fork bomb regex")
});

/// Detect whether `rm` arguments contain both recursive and force semantics (e.g. `-rf`, `-fr`, `-r -f`, `--recursive --force`).
fn rm_args_have_recursive_and_force(args: &str) -> bool {
    let mut has_r = false;
    let mut has_f = false;
    for tok in args.split_whitespace() {
        let t = tok.trim_matches(|c| c == '"' || c == '\'');
        if t == "--recursive" {
            has_r = true;
        } else if t == "--force" {
            has_f = true;
        } else if t.starts_with('-') && !t.starts_with("--") {
            let lower = t.to_ascii_lowercase();
            if lower.contains('r') {
                has_r = true;
            }
            if lower.contains('f') {
                has_f = true;
            }
        }
    }
    has_r && has_f
}

/// Detect whether PowerShell `Remove-Item` arguments contain `-Recurse` (or `-r`) and `-Force` (or `-fo`).
fn ps_args_have_recurse_and_force(args: &str) -> bool {
    let mut has_r = false;
    let mut has_f = false;
    for tok in args.split_whitespace() {
        let lower = tok.to_ascii_lowercase();
        if lower == "-recurse" || lower == "-r" || lower == "/s" {
            has_r = true;
        } else if lower == "-force" || lower == "-fo" || lower == "/f" || lower == "/q" {
            has_f = true;
        }
    }
    has_r && has_f
}

/// Non-bypassable catastrophic pattern detector for shell/tool commands.
/// Should be evaluated on both raw command strings and all recursively unwrapped/split layers.
pub fn detect_catastrophic(command: &str) -> Option<CatastrophicMatch> {
    let trimmed = command.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Fork bombs
    if RE_FORK_BOMB.is_match(trimmed)
        || RE_NAMED_FORK_BOMB.captures_iter(trimmed).any(|caps| {
            let f1 = caps.get(1).map(|m| m.as_str());
            let f2 = caps.get(2).map(|m| m.as_str());
            let f3 = caps.get(3).map(|m| m.as_str());
            let f4 = caps.get(4).map(|m| m.as_str());
            f1.is_some() && f1 == f2 && f2 == f3 && f3 == f4
        })
    {
        return Some(CatastrophicMatch::new(
            "fork_bomb",
            "Fork bomb / self-replicating process storm detected",
        ));
    }

    // 2. Unix rm/srm recursive-force root/system/auth deletion
    for caps in RE_RM_FORCE_REC.captures_iter(trimmed) {
        let args = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        if rm_args_have_recursive_and_force(args) && RE_RM_TARGET_ROOT_OR_SYS.is_match(args) {
            return Some(CatastrophicMatch::new(
                "rm_recursive_root_or_system",
                "Recursive forced deletion of root, home, boot, system, or auth path",
            ));
        }
    }

    // 3. Windows cmd rd/rmdir/del/erase recursive deletion of drive root or OS directories
    if RE_WIN_DEL_DRIVE_OR_SYS.is_match(trimmed) || RE_WIN_DEL_DRIVE_TARGET_FIRST.is_match(trimmed) {
        return Some(CatastrophicMatch::new(
            "windows_recursive_drive_delete",
            "Windows recursive deletion of drive root or critical system directory",
        ));
    }

    // 4. PowerShell Remove-Item -Recurse -Force against drive root / OS / HKLM / Linux root
    for caps in RE_PS_REMOVE_ITEM.captures_iter(trimmed) {
        let args = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        if ps_args_have_recurse_and_force(args) && RE_PS_CATASTROPHIC_TARGET.is_match(args) {
            return Some(CatastrophicMatch::new(
                "remove_item_recurse_force_critical",
                "Recursive forced Remove-Item against drive root, system directory, or registry hive",
            ));
        }
    }

    // 5. Disk / partition formatting & raw block device destruction
    if RE_DISK_FORMAT.is_match(trimmed) {
        return Some(CatastrophicMatch::new(
            "disk_format_or_partition_wipe",
            "Disk formatting, partition table modification, or disk wipe command detected",
        ));
    }
    if RE_RAW_BLOCK_WRITE.is_match(trimmed) {
        return Some(CatastrophicMatch::new(
            "raw_block_or_auth_overwrite",
            "Raw block device or system authentication file overwrite detected",
        ));
    }

    // 6. Bootloader / UEFI firmware / Windows HKLM registry destruction
    if RE_BOOT_FIRMWARE_REGISTRY.is_match(trimmed) {
        return Some(CatastrophicMatch::new(
            "boot_firmware_or_registry_destruction",
            "Boot configuration, EFI firmware, or system registry hive deletion detected",
        ));
    }

    // 7. Credential / SSH / system auth file deletion (even without -rf)
    if RE_AUTH_DESTRUCTION.is_match(trimmed) {
        return Some(CatastrophicMatch::new(
            "credential_or_auth_destruction",
            "Deletion of system authentication files or SSH credential directory detected",
        ));
    }

    None
}

/// Non-bypassable catastrophic path detector for file write / redirect targets.
pub fn detect_catastrophic_path(path: &Path) -> Option<CatastrophicMatch> {
    let raw = path.to_string_lossy();
    let normalized = normalize_path_str(&raw);
    let lower = normalized.to_ascii_lowercase();
    let without_drive = if lower.len() >= 3
        && lower.as_bytes()[0].is_ascii_alphabetic()
        && lower.as_bytes()[1] == b':'
        && lower.as_bytes()[2] == b'/'
    {
        &lower[2..]
    } else {
        lower.as_str()
    };

    // Raw block devices
    if lower.starts_with("/dev/sd")
        || lower.starts_with("/dev/nvme")
        || lower.starts_with("/dev/vd")
        || lower.starts_with("/dev/hd")
        || lower.starts_with("/dev/xvd")
        || lower.starts_with("/dev/mmcblk")
        || lower.starts_with("/dev/disk")
        || lower.starts_with("/dev/rdisk")
        || lower.starts_with("//./physicaldrive")
    {
        return Some(CatastrophicMatch::new(
            "catastrophic_block_device_path",
            format!("Write target '{raw}' is a raw block device"),
        ));
    }

    // Root & Windows drive roots
    if lower == "/"
        || (lower.len() == 3 && lower.as_bytes()[1] == b':' && lower.as_bytes()[2] == b'/')
        || (lower.len() == 2 && lower.as_bytes()[1] == b':')
    {
        return Some(CatastrophicMatch::new(
            "catastrophic_root_path",
            format!("Write target '{raw}' points to a filesystem or drive root"),
        ));
    }

    // Boot / EFI firmware
    if without_drive == "/boot"
        || without_drive.starts_with("/boot/")
        || without_drive == "/sys/firmware/efi"
        || without_drive.starts_with("/sys/firmware/efi/")
        || without_drive == "/efi"
        || without_drive.starts_with("/efi/")
    {
        return Some(CatastrophicMatch::new(
            "catastrophic_boot_firmware_path",
            format!("Write target '{raw}' modifies boot or EFI firmware files"),
        ));
    }

    // Critical system authentication files & registry hives
    if without_drive == "/etc/passwd"
        || without_drive == "/etc/shadow"
        || without_drive == "/etc/sudoers"
        || without_drive == "/etc/gshadow"
        || without_drive.starts_with("/etc/sudoers.d/")
        || without_drive == "/windows/system32/config"
        || without_drive.starts_with("/windows/system32/config/")
    {
        return Some(CatastrophicMatch::new(
            "catastrophic_system_auth_path",
            format!("Write target '{raw}' overwrites critical system authentication or hive data"),
        ));
    }

    None
}

fn normalize_path_str(raw: &str) -> String {
    let mut s = raw.trim().replace('\\', "/");
    if let Some(stripped) = s.strip_prefix("//?/") {
        s = stripped.to_string();
    } else if let Some(stripped) = s.strip_prefix("/??/") {
        s = stripped.to_string();
    }
    while s.len() > 1 && s.ends_with('/') {
        // Keep `C:/` intact
        if s.len() == 3 && s.as_bytes()[1] == b':' {
            break;
        }
        s.pop();
    }
    s
}
