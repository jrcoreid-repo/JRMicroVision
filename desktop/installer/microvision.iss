#define AppName "JR-CORE MicroVision"
#define AppVersion "0.1.10"
#define AppPublisher "JR-CORE Laboratory"

[Setup]
AppId={{83B095D2-1D4D-4ED0-AB5D-491FC876A923}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} v{#AppVersion} Beta
AppPublisher={#AppPublisher}
AppPublisherURL=https://github.com/jrcoreid-repo/JRMicroVision
AppSupportURL=https://github.com/jrcoreid-repo/JRMicroVision/issues
AppUpdatesURL=https://github.com/jrcoreid-repo/JRMicroVision/releases
AppCopyright=Copyright (C) 2027 JR-CORE Laboratory
DefaultDirName={localappdata}\Programs\JR-CORE MicroVision
DefaultGroupName=JR-CORE MicroVision
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
DisableWelcomePage=no
WizardStyle=modern
SetupIconFile=..\.venv-build\microvision.ico
UninstallDisplayIcon={app}\JRMicroVision.exe
InfoAfterFile=thank_you.txt
OutputDir=..\installer-dist
OutputBaseFilename=JR-CORE-MicroVision-0.1.10-beta-Windows-x64-Setup
Compression=lzma2
SolidCompression=yes
VersionInfoVersion=0.1.10.0
VersionInfoCompany=JR-CORE Laboratory
VersionInfoDescription=JR-CORE MicroVision Windows Installer
VersionInfoCopyright=Copyright (C) 2027 JR-CORE Laboratory
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[Files]
Source: "..\dist\JRMicroVision\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "thank_you.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "THIRD_PARTY_NOTICES.txt"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\JR-CORE MicroVision"; Filename: "{app}\JRMicroVision.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\JR-CORE MicroVision"; Filename: "{app}\JRMicroVision.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\JRMicroVision.exe"; Description: "Launch JR-CORE MicroVision"; Flags: nowait postinstall skipifsilent
