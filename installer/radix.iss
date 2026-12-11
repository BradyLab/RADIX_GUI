; RADIX installer (Inno Setup 6). Build with build_installer.ps1, which stages
; build\uv.exe and passes /DAppVersion=... on the command line.
;
; Installs per-user (no admin prompt) to %LOCALAPPDATA%\Programs\RADIX, asks where
; the user's images/results should live, then runs bootstrap.ps1 to create the
; Python environment and download the model.

#ifndef AppVersion
  #define AppVersion "0.0.0-dev"
#endif
#define AppName "RADIX"
; Optional icon: drop installer\radix.ico in place and rebuild; nothing else to edit.
#define IconArg ""
#ifexist "radix.ico"
  #define HaveIcon
  #undef IconArg
  #define IconArg "; IconFilename: ""{app}\radix.ico"""
#endif

[Setup]
AppId={{B6C1E0B7-6F3A-4C2E-9B0E-5D1B7E4A2F10}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=Brady Lab
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=RADIX_Setup_v{#AppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayName={#AppName}
#ifdef Sign
SignTool=radix
#endif
#ifdef HaveIcon
SetupIconFile=radix.ico
UninstallDisplayIcon={app}\radix.ico
#endif

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "..\GUI.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\predict.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\czi_to_tiff.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\radix_launcher.pyw"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\requirements.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\src\*.py"; DestDir: "{app}\src"; Flags: ignoreversion
Source: "..\docs\*"; DestDir: "{app}\docs"; Flags: ignoreversion recursesubdirs
Source: "bootstrap.ps1"; DestDir: "{app}\installer"; Flags: ignoreversion
Source: "runtime.json"; DestDir: "{app}\installer"; Flags: ignoreversion
Source: "..\build\uv.exe"; DestDir: "{app}\tools"; Flags: ignoreversion
#ifdef HaveIcon
Source: "radix.ico"; DestDir: "{app}"; Flags: ignoreversion
#endif

[Icons]
; The shortcut runs the launcher with the private environment's pythonw (no console window).
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\venv\Scripts\pythonw.exe"; Parameters: """{app}\radix_launcher.pyw"""; WorkingDir: "{app}"; Tasks: desktopicon; Comment: "Open RADIX"{#IconArg}
Name: "{group}\{#AppName}"; Filename: "{app}\venv\Scripts\pythonw.exe"; Parameters: """{app}\radix_launcher.pyw"""; WorkingDir: "{app}"; Comment: "Open RADIX"{#IconArg}
Name: "{group}\Repair RADIX (re-download components)"; Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\installer\bootstrap.ps1"""; WorkingDir: "{app}"
Name: "{group}\Open my RADIX data folder"; Filename: "{code:DataDir}"
Name: "{group}\Uninstall RADIX"; Filename: "{uninstallexe}"

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\installer\bootstrap.ps1"""; WorkingDir: "{app}"; StatusMsg: "Setting up RADIX (downloads several GB; this can take 10-20 minutes)..."; Flags: waituntilterminated
Filename: "{app}\venv\Scripts\pythonw.exe"; Parameters: """{app}\radix_launcher.pyw"""; WorkingDir: "{app}"; Description: "Launch RADIX now"; Flags: postinstall nowait skipifsilent

[UninstallDelete]
; Components created after install. The user's data folder is never touched.
Type: filesandordirs; Name: "{app}\venv"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\uv-cache"
Type: filesandordirs; Name: "{app}\model"
Type: filesandordirs; Name: "{app}\tools"
Type: filesandordirs; Name: "{app}\__pycache__"
Type: filesandordirs; Name: "{app}\src\__pycache__"
Type: filesandordirs; Name: "{localappdata}\RADIX"

[Code]
var
  DataDirPage: TInputDirWizardPage;

function PreviousDataDir(): String;
var
  Json: AnsiString;
  P, Q: Integer;
begin
  Result := '';
  if LoadStringFromFile(ExpandConstant('{localappdata}\RADIX\config.json'), Json) then
  begin
    P := Pos('"data_dir": "', Json);
    if P > 0 then
    begin
      Json := Copy(Json, P + 13, Length(Json));
      Q := Pos('"', Json);
      if Q > 0 then
      begin
        Result := Copy(Json, 1, Q - 1);
        StringChangeEx(Result, '\\', '\', True);
      end;
    end;
  end;
end;

procedure InitializeWizard();
var
  Dir: String;
begin
  DataDirPage := CreateInputDirPage(wpSelectDir,
    'Your RADIX data folder',
    'Where should RADIX keep your images and results?',
    'RADIX reads your sample images from this folder, and writes segmentation ' +
    'results next to it. You can pick a different folder later inside RADIX, and ' +
    'uninstalling never deletes it.' + #13#10 + #13#10 + 'Choose a folder, then click Next.',
    False, '');
  DataDirPage.Add('');
  Dir := PreviousDataDir();
  if Dir = '' then
    Dir := ExpandConstant('{userdocs}\RADIX\data');
  DataDirPage.Values[0] := Dir;
end;

function DataDir(Param: String): String;
begin
  Result := DataDirPage.Values[0];
end;

function JsonEscape(S: String): String;
begin
  StringChangeEx(S, '\', '\\', True);
  StringChangeEx(S, '"', '\"', True);
  Result := S;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Dir: String;
begin
  if CurStep = ssInstall then
  begin
    // Written before bootstrap/launch so the first run already uses this folder.
    Dir := DataDir('');
    ForceDirectories(Dir);
    ForceDirectories(ExpandConstant('{localappdata}\RADIX'));
    SaveStringToFile(ExpandConstant('{localappdata}\RADIX\config.json'),
      '{' + #13#10 + '  "data_dir": "' + JsonEscape(Dir) + '"' + #13#10 + '}' + #13#10, False);
  end;
end;
