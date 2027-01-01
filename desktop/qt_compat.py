"""Production uses Qt 6; Qt 5 fallback supports local development/headless tests."""
try:
    from PySide6 import QtCore, QtGui, QtWidgets
    BINDING = "PySide6"
except ImportError:
    try:
        from PySide2 import QtCore, QtGui, QtWidgets
        BINDING = "PySide2 (development)"
    except ImportError:
        from PyQt5 import QtCore, QtGui, QtWidgets
        BINDING = "PyQt5 (development)"

Qt = QtCore.Qt
Signal = getattr(QtCore, "Signal", None) or QtCore.pyqtSignal
def run_app(app):
    return (getattr(app, "exec", None) or app.exec_)()
def run_dialog(dialog):
    return (getattr(dialog, "exec", None) or dialog.exec_)()
