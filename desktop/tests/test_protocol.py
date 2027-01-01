import json,struct,time,unittest
from protocol import Packet,Latest,parse_packet,expression_for,motion_valid,EXPRESSION_LABELS
def packet(header):
    data=json.dumps(header).encode()
    return struct.pack("<I",len(data))+data+b"\xff\xd8test\xff\xd9"
class ProtocolTests(unittest.TestCase):
    def test_exact_pair(self):
        h={"frame_id":7,"sensor_ns":200,"analysis":{"frame_id":7,"sensor_ns":200}}
        self.assertIsNotNone(parse_packet(packet(h)).analysis)
        h["analysis"]["sensor_ns"]=199
        self.assertIsNone(parse_packet(packet(h)).analysis)
        h["frame_id"]=True
        with self.assertRaises(ValueError):parse_packet(packet(h))
    def test_latest(self):
        s=Latest();s.put("a");s.put("b");self.assertEqual(s.get(),(2,"b"));s.clear();self.assertEqual(s.get(),(3,None))
    def test_motion_fresh_and_not_future(self):
        p=Packet(8,200,b"",None,time.monotonic())
        self.assertTrue(motion_valid(p,{"frame_id":7,"grid":[[.1]]},10,10.5))
        self.assertFalse(motion_valid(p,{"frame_id":9,"grid":[[.1]]},10,10.5))
        self.assertFalse(motion_valid(p,{"frame_id":7,"grid":[[.1]]},10,11.1))
    def test_expression_guard(self):
        p=Packet(9,3_000_000_000,b"",None,time.monotonic())
        f={"mesh_status":"ok","track_id":1}
        e={"state":"running","labels":list(EXPRESSION_LABELS),"results":{"1":{"frame_id":8,"sensor_ns":2_000_000_000,"scores":[1,0,0,0,0,0,0]}}}
        self.assertIsNotNone(expression_for(f,p,{"expression":e}))
        e["results"]["1"]["sensor_ns"]=3_100_000_000
        self.assertIsNone(expression_for(f,p,{"expression":e}))
