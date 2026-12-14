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
  DataDirPage: TWizardPage;
  DataDirEdit: TNewEdit;
  DataDirNameEdit: TNewEdit;
  DataDirPreview: TNewStaticText;
  DataDirCreatedByUs: String;  // folder we created on the Next click (removed again if setup is cancelled)
  InstallStarted: Boolean;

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

// The folder RADIX will use: the base folder, plus the optional new subfolder name.
function ChosenDataDir(): String;
var
  Base, SubName: String;
begin
  Base := Trim(DataDirEdit.Text);
  StringChangeEx(Base, '/', '\', True);
  Base := RemoveBackslashUnlessRoot(Base);
  SubName := Trim(DataDirNameEdit.Text);
  if SubName = '' then
    Result := Base
  else
    Result := AddBackslash(Base) + SubName;
end;

procedure DataDirChanged(Sender: TObject);
begin
  DataDirPreview.Caption := 'RADIX will use:  ' + ChosenDataDir();
end;

procedure DataDirBrowseClick(Sender: TObject);
var
  Dir: String;
begin
  Dir := Trim(DataDirEdit.Text);
  if BrowseForFolder('Choose the folder for your RADIX images and results.', Dir, True) then
    DataDirEdit.Text := Dir;
end;

procedure InitializeWizard();
var
  Dir: String;
  Info, FolderLabel, NameLabel: TNewStaticText;
  Browse: TNewButton;
begin
  DataDirPage := CreateCustomPage(wpSelectDir,
    'Your RADIX data folder',
    'Where should RADIX keep your images and results?');

  Info := TNewStaticText.Create(DataDirPage);
  Info.Parent := DataDirPage.Surface;
  Info.AutoSize := False;
  Info.WordWrap := True;
  Info.Left := 0;
  Info.Top := 0;
  Info.Width := DataDirPage.SurfaceWidth;
  Info.Height := ScaleY(62);
  Info.Caption :=
    'RADIX reads your sample images from this folder, and writes segmentation ' +
    'results next to it. You can pick a different folder later inside RADIX, ' +
    'and uninstalling never deletes it.';

  FolderLabel := TNewStaticText.Create(DataDirPage);
  FolderLabel.Parent := DataDirPage.Surface;
  FolderLabel.Caption := 'Folder (type a path or click Browse):';
  FolderLabel.Left := 0;
  FolderLabel.Top := Info.Top + Info.Height + ScaleY(4);

  Browse := TNewButton.Create(DataDirPage);
  Browse.Parent := DataDirPage.Surface;
  Browse.Caption := '&Browse...';
  Browse.Width := ScaleX(90);
  Browse.Height := ScaleY(23);
  Browse.Left := DataDirPage.SurfaceWidth - Browse.Width;
  Browse.Top := FolderLabel.Top + FolderLabel.Height + ScaleY(4);
  Browse.OnClick := @DataDirBrowseClick;

  DataDirEdit := TNewEdit.Create(DataDirPage);
  DataDirEdit.Parent := DataDirPage.Surface;
  DataDirEdit.Left := 0;
  DataDirEdit.Top := Browse.Top + (Browse.Height - ScaleY(21)) div 2;
  DataDirEdit.Width := Browse.Left - ScaleX(8);

  NameLabel := TNewStaticText.Create(DataDirPage);
  NameLabel.Parent := DataDirPage.Surface;
  NameLabel.Caption := 'Optional: create a new folder inside it, named:';
  NameLabel.Left := 0;
  NameLabel.Top := Browse.Top + Browse.Height + ScaleY(14);

  DataDirNameEdit := TNewEdit.Create(DataDirPage);
  DataDirNameEdit.Parent := DataDirPage.Surface;
  DataDirNameEdit.Left := 0;
  DataDirNameEdit.Top := NameLabel.Top + NameLabel.Height + ScaleY(4);
  DataDirNameEdit.Width := ScaleX(220);

  DataDirPreview := TNewStaticText.Create(DataDirPage);
  DataDirPreview.Parent := DataDirPage.Surface;
  DataDirPreview.AutoSize := False;
  DataDirPreview.WordWrap := True;
  DataDirPreview.Left := 0;
  DataDirPreview.Top := DataDirNameEdit.Top + DataDirNameEdit.Height + ScaleY(14);
  DataDirPreview.Width := DataDirPage.SurfaceWidth;
  DataDirPreview.Height := ScaleY(36);

  Dir := PreviousDataDir();
  if Dir = '' then
    Dir := ExpandConstant('{userdocs}\RADIX\data');
  DataDirEdit.Text := Dir;
  DataDirPreview.Caption := 'RADIX will use:  ' + ChosenDataDir();
  DataDirEdit.OnChange := @DataDirChanged;
  DataDirNameEdit.OnChange := @DataDirChanged;
end;

function IsAbsolutePath(P: String): Boolean;
begin
  // C:\folder... or a \\server\share UNC path; rejects relative and drive-relative ("C:foo").
  Result := ((Length(P) >= 3) and (P[2] = ':') and (P[3] = '\')) or
            ((Length(P) >= 3) and (P[1] = '\') and (P[2] = '\'));
end;

// Check the chosen data folder when the user clicks Next, creating it if needed,
// so a bad path is reported right here instead of failing silently later.
function NextButtonClick(CurPageID: Integer): Boolean;
var
  Dir, SubName: String;
  Existed: Boolean;
  I: Integer;
begin
  Result := True;
  if CurPageID <> DataDirPage.ID then
    Exit;

  SubName := Trim(DataDirNameEdit.Text);
  for I := 1 to Length(SubName) do
    if Pos(Copy(SubName, I, 1), '\/:*?"<>|') > 0 then
    begin
      MsgBox('A folder name cannot contain any of these characters:  \ / : * ? " < > |',
        mbError, MB_OK);
      Result := False;
      Exit;
    end;

  Dir := ChosenDataDir();

  if Dir = '' then
  begin
    MsgBox('Please choose a folder, or type a path for a new one.', mbError, MB_OK);
    Result := False;
    Exit;
  end;
  if not IsAbsolutePath(Dir) then
  begin
    MsgBox('Please enter the full path, including the drive (for example ' +
      'C:\Users\you\Documents\RADIX\data), or use Browse.', mbError, MB_OK);
    Result := False;
    Exit;
  end;
  if FileExists(Dir) then
  begin
    MsgBox('"' + Dir + '" is a file, not a folder. Please choose a different name.',
      mbError, MB_OK);
    Result := False;
    Exit;
  end;

  Existed := DirExists(Dir);
  if (not Existed) and (not ForceDirectories(Dir)) then
  begin
    MsgBox('RADIX could not create the folder:' + #13#10 + #13#10 + Dir + #13#10 + #13#10 +
      'Check that the drive exists and you have permission to write there, or ' +
      'choose a different folder.', mbError, MB_OK);
    Result := False;
    Exit;
  end;
  if not Existed then
    DataDirCreatedByUs := Dir;
  DataDirEdit.Text := Dir;
  DataDirNameEdit.Text := '';
end;

// If setup is cancelled before installing, don't leave the empty folder we made.
procedure DeinitializeSetup();
begin
  if (not InstallStarted) and (DataDirCreatedByUs <> '') then
    RemoveDir(DataDirCreatedByUs);  // only succeeds if it is still empty
end;

function DataDir(Param: String): String;
begin
  Result := ChosenDataDir();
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
    InstallStarted := True;
    // Written before bootstrap/launch so the first run already uses this folder.
    Dir := DataDir('');
    ForceDirectories(Dir);
    ForceDirectories(ExpandConstant('{localappdata}\RADIX'));
    SaveStringToFile(ExpandConstant('{localappdata}\RADIX\config.json'),
      '{' + #13#10 + '  "data_dir": "' + JsonEscape(Dir) + '"' + #13#10 + '}' + #13#10, False);
  end;
end;
