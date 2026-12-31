[Setup]
AppId=ManacostLabs.ManacostASR
AppName=Manacost ASR
AppVersion=0.13.0
AppPublisher=Manacost Labs
AppPublisherURL=https://github.com/Manacost-Labs/asr
DefaultDirName={localappdata}\Programs\ManacostASR
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\ManacostASR.exe
OutputDir=..\dist
OutputBaseFilename=ManacostASR-0.13.0-Windows-x64-Setup
WizardStyle=modern
Compression=lzma2/fast
SolidCompression=yes
CloseApplications=no
RestartApplications=no

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[Files]
Source: "..\dist\ManacostASR\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{userprograms}\Manacost ASR"; Filename: "{app}\ManacostASR.exe"
Name: "{userdesktop}\Manacost ASR"; Filename: "{app}\ManacostASR.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\ManacostASR.exe"; Description: "{cm:LaunchProgram,Manacost ASR}"; Flags: nowait postinstall skipifsilent
