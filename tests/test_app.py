import io,json,tempfile,threading,unittest,urllib.request,urllib.error
from http.server import ThreadingHTTPServer
from PIL import Image
from app import analyze_image,make_handler

def png():
    b=io.BytesIO();Image.new('RGB',(200,100)).save(b,'PNG');return b.getvalue()
scripted=lambda image:[([10,10,60,60],3,.8),([100,10,150,40],0,.9)]  # wiring only, never a result

class App(unittest.TestCase):
    def test_records_sorted_and_severity_optional(self):
        jpeg,r=analyze_image(png(),scripted,None)
        self.assertEqual([(x['damage_type'],x['severity']) for x in r],[('D00',None),('D40',None)])
        self.assertEqual(Image.open(io.BytesIO(jpeg)).size,(200,100))
        _,r=analyze_image(png(),scripted,{'medium_from':.01,'high_from':.5})
        self.assertEqual(r[1]['severity'],'high')

    def test_http_round_trip_and_local_only(self):
        with tempfile.TemporaryDirectory() as d:
            s=ThreadingHTTPServer(('127.0.0.1',0),make_handler(lambda c:scripted,None,'test </script>',d))
            threading.Thread(target=s.serve_forever,daemon=True).start();base=f'http://127.0.0.1:{s.server_port}'
            try:
                page=urllib.request.urlopen(base+'/').read().decode()
                self.assertIn('Road Damage Detector',page);self.assertNotIn('test </script>',page)
                j=json.load(urllib.request.urlopen(base+'/detect-image?conf=0.25',data=png()))
                self.assertEqual(len(j['detections']),2)
                for bad in (dict(url=base+'/detect-image',data=b'not an image'),
                            dict(url=base+'/detect-image',data=png(),headers={'Origin':'http://example.com'}),
                            dict(url=base+'/',headers={'Host':'example.com'}),dict(url=base+'/output/../app.py')):
                    with self.assertRaises(urllib.error.HTTPError):urllib.request.urlopen(urllib.request.Request(**bad))
            finally:s.shutdown();s.server_close()
if __name__=='__main__':unittest.main()
