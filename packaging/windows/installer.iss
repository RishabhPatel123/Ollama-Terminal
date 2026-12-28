#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#ifndef SourceExe
  #define SourceExe "..\..\target\release\ollama-term-agent.exe"
#endif
#ifndef ReadmePath
  #define ReadmePath "..\..\README.md"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist"
#endif

[Setup]
AppId={{B48C5E1F-7D2B-4F36-9B61-9A1D7F25A38E}
AppName=Ollama Terminal Agent
AppVersion={#AppVersion}
AppPublisher=RishabhPatel123
AppPublisherURL=https://github.com/RishabhPatel123/Ollama-Terminal
AppSupportURL=https://github.com/RishabhPatel123/Ollama-Terminal/issues
DefaultDirName={autopf}\Ollama Terminal Agent
DefaultGroupName=Ollama Terminal Agent
AllowNoIcons=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputDir}
OutputBaseFilename=ollama-term-agent-windows-x86_64-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\ollama-term-agent.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#SourceExe}"; DestDir: "{app}"; DestName: "ollama-term-agent.exe"; Flags: ignoreversion
Source: "{#ReadmePath}"; DestDir: "{app}"; DestName: "README.md"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\Ollama Terminal Agent"; Filename: "{app}\ollama-term-agent.exe"
Name: "{autodesktop}\Ollama Terminal Agent"; Filename: "{app}\ollama-term-agent.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\ollama-term-agent.exe"; Description: "{cm:LaunchProgram,Ollama Terminal Agent}"; Flags: nowait postinstall skipifsilent
