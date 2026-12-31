import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

from studio_listener import Listener

READY = 'import sys, json, time\nprint(json.dumps({"ready": True}), flush=True)\n'


class ListenerTests(unittest.TestCase):
    """Runs real helper processes that speak the same JSON-lines protocol as studio_whisper.py."""

    def make(self, body, ready=READY, **kw):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.starts = Path(d.name) / "starts"
        script = Path(d.name) / "helper.py"
        script.write_text(f"open({str(self.starts)!r}, 'a').write('x')\n" + ready + textwrap.dedent(body))
        kw.setdefault("start_timeout_s", 5)
        kw.setdefault("line_timeout_s", 5)
        listener = Listener([sys.executable, str(script)], **kw)
        self.addCleanup(listener.close)
        return listener

    ECHO = """
        for row in sys.stdin:
            print(json.dumps({"text": "heard " + json.loads(row)["path"]}), flush=True)
    """

    def test_hears_and_reuses_one_process(self):
        l = self.make(self.ECHO)
        self.assertEqual(l.hear("a.wav"), "heard a.wav")
        self.assertEqual(l.hear(Path("é b.wav")), "heard é b.wav")
        self.assertEqual(self.starts.read_text(), "x")

    def test_passes_on_when_each_word_was_said(self):
        l = self.make("""
            for row in sys.stdin:
                print(json.dumps({"text": "Oh yes.", "words": [["Oh", 0.1, 0.3], ["yes.", 0.4, 0.8]]}), flush=True)
        """)
        heard = l.hear("a.wav")
        self.assertEqual(heard, "Oh yes.")
        self.assertEqual(heard.words, [["Oh", 0.1, 0.3], ["yes.", 0.4, 0.8]])

    def test_a_reply_without_times_has_no_words(self):
        self.assertEqual(self.make(self.ECHO).hear("a.wav").words, [])

    def test_starts_again_after_close(self):
        l = self.make(self.ECHO)
        l.hear("a.wav")
        l.close()
        self.assertEqual(l.hear("b.wav"), "heard b.wav")
        self.assertEqual(self.starts.read_text(), "xx")

    def test_error_reply_is_none_and_the_process_lives_on(self):
        l = self.make("""
            for row in sys.stdin:
                p = json.loads(row)["path"]
                print(json.dumps({"error": "bad file"} if p == "bad" else {"text": p}), flush=True)
        """)
        self.assertIsNone(l.hear("bad"))
        self.assertEqual(l.hear("good"), "good")
        self.assertEqual(self.starts.read_text(), "x")

    def test_missing_command_is_none(self):
        self.assertIsNone(Listener(["/no/such/uv"]).hear("a.wav"))

    def test_after_a_failure_it_waits_before_starting_again(self):
        l = self.make("sys.exit(3)", retry_after_s=0.5)
        self.assertIsNone(l.hear("a.wav"))
        self.assertIsNone(l.hear("a.wav"))
        self.assertEqual(self.starts.read_text(), "x")
        time.sleep(0.6)
        self.assertIsNone(l.hear("a.wav"))
        self.assertEqual(self.starts.read_text(), "xx")

    def test_hung_line_times_out_and_kills_the_process(self):
        l = self.make("time.sleep(60)", line_timeout_s=0.3)
        t0 = time.time()
        self.assertIsNone(l.hear("a.wav"))
        self.assertLess(time.time() - t0, 3)
        self.assertIsNone(l._proc)

    def test_hung_start_times_out(self):
        l = self.make("", ready="import time\ntime.sleep(60)\n", start_timeout_s=0.3)
        self.assertIsNone(l.hear("a.wav"))


if __name__ == "__main__":
    unittest.main()
