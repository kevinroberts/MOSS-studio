import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from studio_turns import caramel_busy
from tests.test_studio_checks import SoundListener
from tests.test_studio_jobs import FakeEngine, StudioCase, wait_for


def until(condition, timeout=5):
    end = time.time() + timeout
    while not condition() and time.time() < end:
        time.sleep(0.01)
    return condition()


class CaramelBusyTests(unittest.TestCase):
    def serve(self, body, code=200):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(code)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass
        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}/api/status"

    def test_busy_only_while_lines_are_pending(self):
        self.assertTrue(caramel_busy(self.serve(json.dumps({"model_loaded": True, "pending_lines": 3}).encode())))
        self.assertFalse(caramel_busy(self.serve(json.dumps({"model_loaded": True, "pending_lines": 0}).encode())))

    def test_no_answer_or_nonsense_means_not_busy(self):
        self.assertFalse(caramel_busy("http://127.0.0.1:9/api/status"))
        for body, code in ((b"oops", 200), (b"[]", 200), (b'{"pending_lines": "x"}', 200), (b"{}", 500)):
            self.assertFalse(caramel_busy(self.serve(body, code)))


class TurnTests(StudioCase):
    def setUp(self):
        super().setUp()
        self.busy = threading.Event()

    def start(self, engine=None, **kw):
        return self.make(engine, busy_elsewhere=self.busy.is_set, turn_poll_s=0.02, **kw)

    def test_waits_until_the_other_studio_is_done(self):
        self.busy.set()
        s = self.start()
        jid = s.create_job("A: one.")["id"]
        self.assertTrue(until(lambda: s.get_job(jid)["waiting_for"] == "Caramel Studio"))
        self.assertEqual(s.status()["waiting_for"], "Caramel Studio")
        self.assertEqual(self.engines, [])  # the model isn't even loaded
        self.busy.clear()
        j = wait_for(s, jid)
        self.assertEqual((j["status"], j["waiting_for"], s.status()["waiting_for"]), ("done", None, None))

    def test_lets_go_of_the_model_while_waiting_between_lines(self):
        gate = threading.Event()
        s = self.start(FakeEngine(gate))
        jid = s.create_job("A: one.\nB: two.")["id"]
        self.assertTrue(until(lambda: s.model_loaded))
        self.busy.set()
        gate.set()
        self.assertTrue(until(lambda: s.status()["waiting_for"] and not s.model_loaded))
        self.assertEqual(s.get_job(jid)["progress"]["done"], 1)
        self.busy.clear()
        self.assertEqual(wait_for(s, jid)["status"], "done")
        self.assertEqual(len(self.engines), 2)

    def test_deleting_the_job_ends_the_wait(self):
        self.busy.set()
        s = self.start()
        jid = s.create_job("A: one.\nB: two.")["id"]
        self.assertTrue(until(lambda: s.status()["waiting_for"]))
        s.delete_job(jid)
        self.assertTrue(until(lambda: s.status()["pending_lines"] == 0))
        self.assertIsNone(s.status()["waiting_for"])

    def test_word_checks_wait_too_and_cancelling_ends_the_wait(self):
        self.busy.set()
        engine = FakeEngine()
        s = self.start(engine, listener=SoundListener(engine), reference=lambda text, path: path.write_text(text))
        check = s.checks.create("The cortex.")
        self.assertTrue(until(lambda: s.status()["waiting_for"]))
        self.assertEqual(s.checks.get(check["id"])["progress"]["done"], 0)
        s.checks.delete(check["id"])
        self.assertTrue(until(lambda: s.status()["pending_lines"] == 0))

    def test_stopping_the_studio_does_not_hang_on_the_wait(self):
        self.busy.set()
        s = self.start()
        s.create_job("A: one.\nB: two.")
        self.assertTrue(until(lambda: s.status()["waiting_for"]))
        t0 = time.time()
        s.shutdown()
        self.assertLess(time.time() - t0, 2)
        self.assertFalse(s._worker.is_alive())


if __name__ == "__main__":
    unittest.main()
