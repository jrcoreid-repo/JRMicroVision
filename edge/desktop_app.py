"""Windows desktop shell. The recorder and viewer share a private loopback origin."""
import argparse
import threading
from pathlib import Path
from recorder_service import LocalServer, Manager
from record_session import EdgeClient

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--url",default="http://10.77.0.2:8000")
    p.add_argument("--root",type=Path,default=Path.home()/"JRMicroVision_Records")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    manager=Manager(EdgeClient(args.url,""),args.root.resolve(),2*1024**3)
    server=LocalServer(0,manager)
    if args.self_test:
        assert manager.photos_available and manager.render_available
        assert b"recPair" in server.page
        server.server_close();return
    import webview
    threading.Thread(target=server.serve_forever,daemon=True).start()
    window=webview.create_window("JR-CORE MicroVision",server.origin,width=1280,height=850,min_size=(800,600))
    def closing():
        if manager.thread and manager.thread.is_alive():
            manager.request_stop()
            return False
        return True
    window.events.closing+=closing
    try:webview.start(gui="edgechromium")
    finally:
        manager.request_stop();server.shutdown();server.server_close()
        if manager.thread:manager.thread.join()
if __name__=="__main__":main()
