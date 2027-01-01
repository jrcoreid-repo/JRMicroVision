"""Native Qt offline analysis / render dialog."""
from pathlib import Path
import time
from qt_compat import QtCore as C, QtGui as G, QtWidgets as W
from analysis_job import AnalysisJob, inspect_project, find_ffmpeg

class AnalysisDialog(W.QDialog):
    def __init__(self,parent,root,selected=None):
        super().__init__(parent)
        self.setWindowTitle("MicroVision · Analysis & Render");self.setMinimumWidth(570)
        self.root=Path(root);self.project=None;self.job=None
        layout=W.QVBoxLayout(self);layout.setContentsMargins(20,20,20,20);layout.setSpacing(12)
        heading=W.QLabel("Analysis & Render");heading.setObjectName("title");layout.addWidget(heading)
        note=W.QLabel("Open a completed research session. Process saved data locally, without jrcore-edgeAI or a new inference pass.");note.setWordWrap(True);layout.addWidget(note)
        row=W.QHBoxLayout();self.path=W.QLineEdit();self.path.setReadOnly(True);self.path.setPlaceholderText("Select the folder containing session.json")
        self.browse=W.QPushButton("Open project…");self.browse.clicked.connect(self.select)
        row.addWidget(self.path,1);row.addWidget(self.browse);layout.addLayout(row)
        self.info=W.QLabel("No project selected.");self.info.setWordWrap(True);self.info.setObjectName("muted");layout.addWidget(self.info)
        self.video=W.QCheckBox("Render annotated MP4 (up to 1080p, per segment)");self.video.setChecked(True);self.video.toggled.connect(self.refresh);layout.addWidget(self.video)
        self.audio=W.QLabel("Audio: USB capture will be enabled in a future jrcore-edgeAI update.");self.audio.setWordWrap(True);self.audio.setObjectName("muted");layout.addWidget(self.audio)
        hint=W.QLabel("Output: analysis_results/ · offline report, charts, track summary, and optional rendered videos. Originals remain unchanged. Existing reports and finished video segments are reused.");hint.setWordWrap(True);hint.setObjectName("muted");layout.addWidget(hint)
        self.phase=W.QLabel("Ready");self.phase.setObjectName("section");layout.addWidget(self.phase)
        self.detail=W.QLabel("");self.detail.setWordWrap(True);layout.addWidget(self.detail)
        self.progress=W.QProgressBar();self.progress.setRange(0,0);self.progress.setTextVisible(False);self.progress.hide();layout.addWidget(self.progress)
        row=W.QHBoxLayout();self.start=W.QPushButton("Start analysis");self.start.setObjectName("primary");self.start.clicked.connect(self.begin)
        self.stop=W.QPushButton("Stop after current segment");self.stop.clicked.connect(self.cancel);self.stop.setEnabled(False)
        self.open_report=W.QPushButton("Open report");self.open_report.clicked.connect(lambda:self.open_result("report"));self.open_report.setEnabled(False)
        self.open_folder=W.QPushButton("Results");self.open_folder.clicked.connect(lambda:self.open_result("folder"));self.open_folder.setEnabled(False)
        self.close_button=W.QPushButton("Close");self.close_button.clicked.connect(self.reject)
        for b in (self.start,self.stop,self.open_report,self.open_folder,self.close_button):row.addWidget(b)
        layout.addLayout(row)
        self.timer=C.QTimer(self);self.timer.timeout.connect(self.tick);self.timer.start(250)
        if selected:self.load(Path(selected))
        self.refresh()
    def select(self):
        folder=W.QFileDialog.getExistingDirectory(self,"Open MicroVision project",str(self.project or self.root))
        if folder:self.load(Path(folder))
    def load(self,folder):
        self.job=None;self.project=None;self.path.setText(str(folder));self.info.setText("Checking project…")
        self.open_report.setEnabled(False);self.open_folder.setEnabled(False)
        try:
            root,m,video,audio=inspect_project(folder);self.project=root
            self.info.setText(f"{m.get('session_id',root.name)}  ·  {len(m['parts'])} segments  ·  {m.get('counts',{}).get('video',0):,} source frames")
            self.audio.setText(f"Audio: {audio}/{video} source segments have timestamped WAV sidecars." if audio else "Audio: none recorded. Video export will be silent.")
            self.phase.setText("Ready");self.detail.setText("")
            self.video.setEnabled(bool(video and find_ffmpeg()))
            self.video.setChecked(bool(video and find_ffmpeg()))
            if video and not find_ffmpeg():self.detail.setText("FFmpeg unavailable; report-only mode.")
            self.open_folder.setEnabled((root/"analysis_results").is_dir())
            self.open_report.setEnabled((root/"analysis_results/report/index.html").is_file())
        except Exception as exc:
            self.info.setText(str(exc));self.phase.setText("Invalid project")
        self.refresh()
    def refresh(self,*_):
        busy=bool(self.job and self.job.thread.is_alive())
        self.start.setEnabled(self.project is not None and not busy)
        self.start.setText("Start analysis && render" if self.video.isChecked() else "Generate report")
    def begin(self):
        if self.project is None or (self.job and self.job.thread.is_alive()):return
        self.job=AnalysisJob(self.project,self.video.isChecked())
        self.browse.setEnabled(False);self.video.setEnabled(False);self.close_button.setEnabled(False)
        self.open_report.setEnabled(False);self.open_folder.setEnabled(False);self.stop.setEnabled(self.video.isChecked())
        self.progress.show();self.timer.start(250);self.refresh();self.tick()
    def cancel(self):
        if self.job:self.job.stop.set();self.stop.setEnabled(False)
    def tick(self):
        if not self.job:return
        s=self.job.snapshot();busy=self.job.thread.is_alive()
        elapsed=int(time.monotonic()-s["started"])
        self.phase.setText(s["phase"]+(f" · {elapsed//60:02d}:{elapsed%60:02d}" if busy else ""))
        self.detail.setText(s.get("detail","")+("\nStopping at next safe boundary…" if busy and self.job.stop.is_set() else ""))
        if not busy:
            self.progress.hide();self.browse.setEnabled(True);self.close_button.setEnabled(True);self.stop.setEnabled(False)
            self.video.setEnabled(bool(find_ffmpeg() and self.project and any(self.project.glob("part_*/clean_4k.mkv"))))
            self.open_folder.setEnabled(bool(self.project and (self.project/"analysis_results").is_dir()))
            self.open_report.setEnabled(bool(self.project and (self.project/"analysis_results/report/index.html").is_file()))
            self.refresh();self.timer.stop()
    def open_result(self,kind):
        if self.project:
            p=self.project/"analysis_results"
            if kind=="report":p=p/"report/index.html"
            if p.exists():G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(p)))
    def reject(self):
        if self.job and self.job.thread.is_alive():return
        super().reject()
    def closeEvent(self,event):
        if self.job and self.job.thread.is_alive():event.ignore();return
        super().closeEvent(event)
