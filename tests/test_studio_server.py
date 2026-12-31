import json
import shutil
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from studio import make_listener, make_server
from studio_jobs import Studio
from tests.test_studio_checks import SoundListener
from tests.test_studio_jobs import VOICES, FakeEngine


class ServerCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.studio = Studio(FakeEngine, self.root, lambda: VOICES, use_caffeinate=False)
        self.server = make_server(self.studio, port=0)
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.studio.shutdown()
        shutil.rmtree(self.root, ignore_errors=True)

    def call(self, path, body=None, method=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    def wait_done(self, job_id):
        for _ in range(250):
            _, _, body = self.call(f"/api/jobs/{job_id}")
            job = json.loads(body)
            if job["status"] in ("done", "error"):
                return job
            time.sleep(0.02)
        self.fail("job never finished")


class ApiTests(ServerCase):
    def test_index_html_served(self):
        code, headers, body = self.call("/")
        self.assertEqual(code, 200)
        self.assertIn("text/html", headers["Content-Type"])
        self.assertIn(b"MOSS Studio", body)

    def test_status_endpoint(self):
        code, _, body = self.call("/api/status")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body), {"model_loaded": False, "pending_lines": 0, "active": None, "waiting_for": None})

    def test_voices(self):
        code, _, body = self.call("/api/voices")
        self.assertEqual(code, 200)
        data = json.loads(body)
        self.assertEqual(data["voices"], list(VOICES))
        self.assertEqual(data, {"voices": list(VOICES)})

    def test_page_has_no_tones_or_caramel_left(self):
        page = self.call("/")[2].decode()
        for word in ("caramel", "tone", "quality", "studio.example.com", "7861"):
            self.assertNotIn(word, page.lower())

    def test_only_this_mac_is_listened_to(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_a_tone_or_quality_field_is_refused_not_ignored(self):
        for path in ("/api/jobs", "/api/parse", "/api/checks"):
            for extra in ({"tone": "serious"}, {"quality": "draft"}):
                code, _, body = self.call(path, {"script": "Hi.", **extra})
                self.assertEqual(code, 400, (path, extra))
                self.assertIn(list(extra)[0], json.loads(body)["error"])

    def test_create_poll_download_wav(self):
        code, _, body = self.call("/api/jobs", {"script": "Maria: Hi.\nJames: Hey!"})
        self.assertEqual(code, 201)
        job = json.loads(body)
        self.assertEqual(job["mode"], "dialog")
        job = self.wait_done(job["id"])
        self.assertEqual(job["status"], "done")
        code, headers, wav = self.call(job["episode"]["wav"])
        self.assertEqual(code, 200)
        self.assertEqual(headers["Content-Type"], "audio/wav")
        self.assertIn(f"moss-{job['id']}.wav", headers["Content-Disposition"])
        self.assertEqual(wav[:4], b"RIFF")
        code, _, line = self.call(job["lines"][0]["url"])
        self.assertEqual((code, line[:4]), (200, b"RIFF"))

    def test_range_request_for_safari_audio(self):
        job = self.wait_done(json.loads(self.call("/api/jobs", {"script": "A: one."})[2])["id"])
        req = urllib.request.Request(self.base + job["episode"]["wav"], headers={"Range": "bytes=0-3"})
        with urllib.request.urlopen(req, timeout=5) as r:
            self.assertEqual(r.status, 206)
            self.assertEqual(r.read(), b"RIFF")
            self.assertTrue(r.headers["Content-Range"].startswith("bytes 0-3/"))
            self.assertEqual(r.headers["Accept-Ranges"], "bytes")

    def test_download_query_sets_attachment(self):
        job = self.wait_done(json.loads(self.call("/api/jobs", {"script": "A: one."})[2])["id"])
        _, headers, _ = self.call(job["episode"]["wav"] + "?download=1")
        self.assertTrue(headers["Content-Disposition"].startswith("attachment"))

    def test_mp3_download(self):
        job = json.loads(self.call("/api/jobs", {"script": "Just one line."})[2])
        job = self.wait_done(job["id"])
        code, headers, body = self.call(job["episode"]["mp3"])
        self.assertEqual(code, 200)
        self.assertEqual(headers["Content-Type"], "audio/mpeg")
        self.assertGreater(len(body), 1000)

    def test_bad_script_400_with_message(self):
        code, _, body = self.call("/api/jobs", {"script": "Maria [angry]: Hi."})
        self.assertEqual(code, 400)
        self.assertIn("angry", json.loads(body)["error"])
        code, _, body = self.call("/api/jobs", {"script": "Hi.", "voice": "robot"})
        self.assertEqual(code, 400)

    def test_bad_json_400(self):
        req = urllib.request.Request(self.base + "/api/jobs", data=b"{nope",
                                     headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(cm.exception.code, 400)

    def test_unknown_job_and_line_404(self):
        for path in ("/api/jobs/nope", "/api/jobs/nope/episode.wav", "/api/jobs/nope/lines/1.wav",
                     "/nothing-here"):
            code, _, body = self.call(path)
            self.assertEqual(code, 404, path)
        code, _, _ = self.call("/api/jobs/nope/lines/1/retake", {}, method="POST")
        self.assertEqual(code, 404)
        job = json.loads(self.call("/api/jobs", {"script": "A: one."})[2])
        self.wait_done(job["id"])
        self.assertEqual(self.call(f"/api/jobs/{job['id']}/lines/9.wav")[0], 404)
        self.assertEqual(self.call(f"/api/jobs/{job['id']}/lines/9/retake", {}, method="POST")[0], 404)
        self.assertEqual(self.call(f"/api/jobs/{job['id']}/lines/x/retake", {}, method="POST")[0], 404)

    def test_retake_endpoint(self):
        job = json.loads(self.call("/api/jobs", {"script": "A: one.\nB: two."})[2])
        self.wait_done(job["id"])
        code, _, body = self.call(f"/api/jobs/{job['id']}/lines/2/retake", {}, method="POST")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["lines"][1]["status"], "queued")
        job = self.wait_done(job["id"])
        self.assertNotEqual(job["lines"][1]["seed"], 697)


class EditAndCaptionTests(ServerCase):
    def test_edit_endpoint(self):
        job = self.wait_done(json.loads(self.call("/api/jobs", {"script": "A: one.\nB: two."})[2])["id"])
        code, _, body = self.call(f"/api/jobs/{job['id']}/lines/2/edit", {"text": "two, edited."})
        self.assertEqual(code, 200)
        line = json.loads(body)["lines"][1]
        self.assertEqual((line["text"], line["status"]), ("two, edited.", "queued"))
        self.assertEqual(self.wait_done(job["id"])["status"], "done")

    def test_edit_errors(self):
        job = self.wait_done(json.loads(self.call("/api/jobs", {"script": "A: one."})[2])["id"])
        self.assertEqual(self.call(f"/api/jobs/{job['id']}/lines/1/edit", {"tone": "angry"})[0], 400)
        self.assertEqual(self.call(f"/api/jobs/{job['id']}/lines/1/edit", {})[0], 400)
        self.assertEqual(self.call(f"/api/jobs/{job['id']}/lines/9/edit", {"text": "x"})[0], 404)
        self.assertEqual(self.call("/api/jobs/abcdefabcdef/lines/1/edit", {"text": "x"})[0], 404)

    def test_srt_download(self):
        job = self.wait_done(json.loads(self.call("/api/jobs", {"script": "Maria: Hi.\nJames: Hey."})[2])["id"])
        code, headers, body = self.call(job["episode"]["srt"] + "?download=1")
        self.assertEqual(code, 200)
        self.assertTrue(headers["Content-Type"].startswith("application/x-subrip"))
        self.assertIn(f"moss-{job['id']}.srt", headers["Content-Disposition"])
        self.assertTrue(headers["Content-Disposition"].startswith("attachment"))
        self.assertTrue(body.decode().startswith("1\n00:00:00,000 --> 00:00:00,500\nMaria: Hi."))

    def test_srt_404_for_unknown_job(self):
        self.assertEqual(self.call("/api/jobs/abcdefabcdef/episode.srt")[0], 404)


class ParseTests(ServerCase):
    def test_parse_endpoint(self):
        code, _, body = self.call("/api/parse", {"script": "Maria: Hi.\nJames: Hey!"})
        self.assertEqual(code, 200)
        data = json.loads(body)
        self.assertEqual(data["mode"], "dialog")
        self.assertEqual([l["voice"] for l in data["lines"]], list(VOICES))
        self.assertEqual(self.studio.status()["pending_lines"], 0)

    def test_parse_error_is_400_with_message(self):
        code, _, body = self.call("/api/parse", {"script": "Hi.\n\nJames [serious]: Hey.", "mode": "narration"})
        self.assertEqual(code, 400)
        self.assertIn("[serious]", json.loads(body)["error"])

    def test_parse_needs_json(self):
        req = urllib.request.Request(self.base + "/api/parse", data=b'{"script": "Hi."}',
                                     headers={"Content-Type": "text/plain"})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(cm.exception.code, 415)


class CrossSiteTests(ServerCase):
    def raw(self, path, data=None, headers=None):
        req = urllib.request.Request(self.base + path, data=data, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    def test_post_requires_json_content_type(self):
        self.assertEqual(self.raw("/api/jobs", b'{"script": "Hi."}', {"Content-Type": "text/plain"}), 415)
        self.assertEqual(self.raw("/api/jobs", b'{"script": "Hi."}'), 415)

    def test_foreign_host_header_rejected(self):
        self.assertEqual(self.raw("/", headers={"Host": "evil.example"}), 403)
        self.assertEqual(self.raw("/api/jobs", b'{"script": "Hi."}',
                                  {"Host": "evil.example:7862", "Content-Type": "application/json"}), 403)

    def test_known_hosts_accepted(self):
        port = self.server.server_port
        for host in (f"127.0.0.1:{port}", f"localhost:{port}"):
            self.assertEqual(self.raw("/", headers={"Host": host}), 200)
        self.assertEqual(self.raw("/", headers={"Host": "studio.example.com"}), 403)

    def test_cross_site_fetch_rejected(self):
        self.assertEqual(self.raw("/api/jobs", b'{"script": "Hi."}',
                                  {"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"}), 403)
        self.assertEqual(self.raw("/api/jobs", b'{"script": "Hi."}',
                                  {"Content-Type": "application/json", "Sec-Fetch-Site": "same-origin"}), 201)


class ListDeleteGapTests(ServerCase):
    def test_list_jobs(self):
        self.assertEqual(json.loads(self.call("/api/jobs")[2]), {"jobs": []})
        jid = json.loads(self.call("/api/jobs", {"script": "Maria: Hi."})[2])["id"]
        self.wait_done(jid)
        code, _, body = self.call("/api/jobs")
        self.assertEqual(code, 200)
        jobs = json.loads(body)["jobs"]
        self.assertEqual([(j["id"], j["status"], j["title"]) for j in jobs], [(jid, "done", "Maria: Hi.")])

    def test_delete_job(self):
        jid = json.loads(self.call("/api/jobs", {"script": "Maria: Hi."})[2])["id"]
        code, _, body = self.call(f"/api/jobs/{jid}", method="DELETE")
        self.assertEqual((code, json.loads(body)), (200, {"deleted": jid}))
        self.assertEqual(self.call(f"/api/jobs/{jid}")[0], 404)
        self.assertEqual(self.call(f"/api/jobs/{jid}", method="DELETE")[0], 404)
        self.assertEqual(self.call("/api/jobs/zz", method="DELETE")[0], 404)

    def test_delete_refuses_cross_site_and_foreign_hosts(self):
        jid = json.loads(self.call("/api/jobs", {"script": "Maria: Hi."})[2])["id"]
        for headers in ({"Sec-Fetch-Site": "cross-site"}, {"Host": "evil.example"}):
            req = urllib.request.Request(f"{self.base}/api/jobs/{jid}", method="DELETE", headers=headers)
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(cm.exception.code, 403)
        self.assertEqual(self.call(f"/api/jobs/{jid}")[0], 200)

    def test_full_queue_is_429(self):
        self.studio.max_pending_lines = 1
        code, _, body = self.call("/api/jobs", {"script": "A: one.\nB: two."})
        self.assertEqual(code, 429)
        self.assertIn("limit is 1", json.loads(body)["error"])

    def test_gap_endpoint(self):
        jid = json.loads(self.call("/api/jobs", {"script": "A: one.\nB: two."})[2])["id"]
        before = self.wait_done(jid)["episode"]["duration"]
        code, _, body = self.call(f"/api/jobs/{jid}/lines/1/gap", {"ms": 1350})
        self.assertEqual(code, 200)
        job = json.loads(body)
        self.assertEqual(job["lines"][0]["gap_after_ms"], 1350)
        self.assertAlmostEqual(job["episode"]["duration"], before + 1.0, places=3)

    def test_pronunciations(self):
        listed = lambda reply: (reply[0], json.loads(reply[2]))
        self.assertEqual(listed(self.call("/api/pronunciations")), (200, {"pronunciations": []}))
        entry = {"word": "Cantor dust", "say": "Canter dust"}
        self.assertEqual(listed(self.call("/api/pronunciations", entry)), (200, {"pronunciations": [entry]}))
        self.assertEqual(self.call("/api/pronunciations", {"word": "Cantor"})[0], 400)
        self.assertEqual(self.call("/api/pronunciations", {"word": "x", "say": "[happy]"})[0], 400)
        self.assertEqual(listed(self.call("/api/pronunciations/cantor%20dust", method="DELETE")),
                         (200, {"pronunciations": []}))
        self.assertEqual(self.call("/api/pronunciations/cantor%20dust", method="DELETE")[0], 404)

    def test_page_has_a_pronunciation_list(self):
        self.assertIn('id="sayForm"', self.call("/")[2].decode())

    def test_gap_errors(self):
        jid = json.loads(self.call("/api/jobs", {"script": "A: one.\nB: two."})[2])["id"]
        self.assertEqual(self.call(f"/api/jobs/{jid}/lines/1/gap", {"ms": 99999})[0], 400)
        self.assertEqual(self.call(f"/api/jobs/{jid}/lines/1/gap", {"ms": "soon"})[0], 400)
        self.assertEqual(self.call(f"/api/jobs/{jid}/lines/1/gap", {})[0], 400)
        self.assertEqual(self.call(f"/api/jobs/{jid}/lines/2/gap", {"ms": 500})[0], 404)
        self.assertEqual(self.call("/api/jobs/aaaaaaaaaaaa/lines/1/gap", {"ms": 500})[0], 404)

    def test_huge_numbers_are_400_not_a_dropped_connection(self):
        jid = json.loads(self.call("/api/jobs", {"script": "A: one.\nB: two."})[2])["id"]
        self.assertEqual(self.call(f"/api/jobs/{jid}/lines/1/gap", {"ms": 1e400})[0], 400)
        self.assertEqual(self.call("/api/jobs", {"script": "A: one.", "gap_ms": 1e400})[0], 400)


class ListenerSetupTests(unittest.TestCase):
    def test_runs_the_whisper_script_with_uv(self):
        listener = make_listener(which=lambda name: f"/opt/bin/{name}")
        self.assertEqual(listener.command[:4], ["/opt/bin/uv", "run", "--no-project", "--script"])
        self.assertTrue(Path(listener.command[4]).is_file())

    def test_without_uv_there_is_no_listener(self):
        self.assertIsNone(make_listener(which=lambda name: None))


class WordCheckApiTests(ServerCase):
    def setUp(self):
        super().setUp()
        engine = FakeEngine()
        self.studio.shutdown()
        listener = SoundListener(engine, cortex="Cortez", kortex="Cortez")
        self.studio = self.server.studio = Studio(lambda: engine, self.root, lambda: VOICES, use_caffeinate=False,
                                                  listener=listener, reference=lambda text, path: path.write_text(text))

    def checked(self, check_id):
        for _ in range(250):
            code, _, body = self.call(f"/api/checks/{check_id}")
            check = json.loads(body)
            if check["status"] == "done":
                return check
            time.sleep(0.02)
        self.fail("check never finished")

    def test_check_listen_try_accept_and_delete(self):
        code, _, body = self.call("/api/checks", {"script": "The cortex.", "voice": VOICES[1]})
        self.assertEqual(code, 201)
        check = self.checked(json.loads(body)["id"])
        [w] = check["words"]
        self.assertEqual((w["word"], w["heard"], w["suggestion"], w["voice"]), ("cortex", "Cortez", "cor-tex", VOICES[1]))
        for which in ("wrong", "suggestion"):
            code, headers, wav = self.call(w[f"{which}_url"])
            self.assertEqual((code, headers["Content-Type"], wav[:4]), (200, "audio/wav", b"RIFF"))
        code, _, body = self.call(f"/api/checks/{check['id']}/try", {"word": "cortex", "spellings": ["kor tecks"]})
        self.assertEqual(code, 200)
        self.assertEqual(self.checked(check["id"])["words"][0]["tried"][-1]["say"], "kor tecks")
        self.assertEqual(self.call(f"/api/checks/{check['id']}", method="DELETE")[0], 200)
        self.assertEqual(self.call(f"/api/checks/{check['id']}")[0], 404)
        self.assertEqual(self.call(w["wrong_url"])[0], 404)

    def test_plain_errors(self):
        self.assertEqual(self.call("/api/checks", {"script": ""})[0], 400)
        self.assertEqual(self.call("/api/checks", {"script": "[sad] Hi."})[0], 400)
        self.assertEqual(self.call("/api/checks/0123456789ab/try", {"word": "x", "spellings": ["y"]})[0], 404)
        self.assertEqual(self.call("/api/checks/0123456789ab", method="DELETE")[0], 404)
        check = json.loads(self.call("/api/checks", {"script": "The cortex."})[2])
        self.assertEqual(self.call(f"/api/checks/{check['id']}/try", {"word": "gametes", "spellings": ["y"]})[0], 404)
        self.assertEqual(self.call(f"/api/checks/{check['id']}/try", {"word": "cortex", "spellings": "y"})[0], 400)

    def test_a_second_check_waits_its_turn(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        self.studio._loaded_engine().gate = gate
        self.assertEqual(self.call("/api/checks", {"script": "The cortex."})[0], 201)
        code, _, body = self.call("/api/checks", {"script": "The gametes."})
        self.assertEqual(code, 409)
        self.assertIn("still running", json.loads(body)["error"])

    def test_other_sites_cannot_start_or_stop_one(self):
        req = urllib.request.Request(self.base + "/api/checks", data=b'{"script": "The cortex."}',
                                     headers={"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"})
        with self.assertRaises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(err.exception.code, 403)
        err.exception.close()

    def test_page_offers_the_check(self):
        page = self.call("/")[2].decode()
        self.assertIn('id="checkBtn"', page)
        self.assertIn("/api/checks", page)


if __name__ == "__main__":
    unittest.main()
