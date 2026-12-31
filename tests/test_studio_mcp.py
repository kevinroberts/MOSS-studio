"""Tests for mcp-server/moss_studio_mcp.py. They need the MCP SDK, so run them under uv:

    uv run --no-project --with "mcp>=2.4,<3" python -m unittest tests.test_studio_mcp

The Studio server itself runs in a subprocess under this repo's .venv, with the fake engine.
"""
import asyncio
import importlib.util
import os
import subprocess
import sys
import tempfile
import shutil
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "mcp-server" / "moss_studio_mcp.py"
VENV_PY = REPO / ".venv" / "bin" / "python"


def load_module():
    spec = importlib.util.spec_from_file_location("moss_studio_mcp", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeCtx:
    def __init__(self):
        self.progress = []

    async def report_progress(self, progress, total=None, message=None):
        self.progress.append((progress, total, message))


DIALOG = "Maria: So, we finally did it.\nJames: We actually did it!"


class McpCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_module()
        cls.proc = subprocess.Popen([str(VENV_PY), "-m", "tests.fake_studio_server"], cwd=REPO,
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        cls.addClassCleanup(cls.proc.stdout.close)
        cls.addClassCleanup(cls.proc.wait, 10)
        cls.addClassCleanup(cls.proc.terminate)
        port = int(cls.proc.stdout.readline())
        cls.url = f"http://127.0.0.1:{port}"

    def setUp(self):
        os.environ["MOSS_STUDIO_URL"] = self.url
        self.save_dir = Path(tempfile.mkdtemp())
        os.environ["MOSS_STUDIO_SAVE_DIR"] = str(self.save_dir)
        self.ctx = FakeCtx()

    def tearDown(self):
        shutil.rmtree(self.save_dir, ignore_errors=True)

    def run_(self, coro):
        return asyncio.run(coro)

    def render(self, script=DIALOG, **kw):
        kw.setdefault("wait_seconds", 30)
        return self.run_(self.m.render_episode(script, ctx=self.ctx, **kw))


class PreviewTests(McpCase):
    def test_preview_shows_speakers_and_text(self):
        p = self.run_(self.m.preview_script(DIALOG))
        self.assertEqual(p["mode"], "dialog")
        self.assertEqual([(l["speaker"], l["text"]) for l in p["lines"]],
                         [("Maria", "So, we finally did it."), ("James", "We actually did it!")])

    def test_preview_narration_in_a_chosen_voice(self):
        p = self.run_(self.m.preview_script("Back up first.\n\nThen open the app.", voice="narrator-2"))
        self.assertEqual(p["mode"], "narration")
        self.assertEqual(p["lines"][0]["voice"], "narrator-2")

    def test_preview_error_becomes_tool_error(self):
        with self.assertRaises(self.m.ToolError) as cm:
            self.run_(self.m.preview_script("James [serious]: Hello.", mode="narration"))
        self.assertIn("[serious]", str(cm.exception))

    def test_list_voices(self):
        self.assertEqual(self.run_(self.m.list_voices()), {"voices": ["narrator", "narrator-2"]})

    def test_waiting_for_caramel_is_explained(self):
        view = {"id": "a", "status": "queued", "mode": "narration", "waiting_for": "Caramel Studio", "progress": {}, "lines": []}
        self.assertIn("waiting for Caramel Studio", self.m._summary(view)["next"])

    def test_unreachable_server_names_the_url(self):
        os.environ["MOSS_STUDIO_URL"] = "http://127.0.0.1:9"
        with self.assertRaises(self.m.ToolError) as cm:
            self.run_(self.m.preview_script(DIALOG))
        self.assertIn("http://127.0.0.1:9", str(cm.exception))


class PronunciationTests(McpCase):
    def test_set_render_and_remove(self):
        self.addCleanup(lambda: self.run_(self.m.list_pronunciations())["pronunciations"] and
                        self.run_(self.m.remove_pronunciation("Cantor")))
        entry = {"word": "Cantor", "say": "Canter"}
        self.assertEqual(self.run_(self.m.set_pronunciation("Cantor", "Canter")), {"pronunciations": [entry]})
        self.assertEqual(self.run_(self.m.list_pronunciations()), {"pronunciations": [entry]})
        job = self.render("Cantor dust.\n\nPlain words.", mode="narration")
        self.assertEqual([(l["text"], l.get("spoken")) for l in job["lines"]],
                         [("Cantor dust.", "Canter dust."), ("Plain words.", None)])
        self.assertEqual(self.run_(self.m.remove_pronunciation("cantor")), {"pronunciations": []})
        with self.assertRaises(self.m.ToolError) as cm:
            self.run_(self.m.remove_pronunciation("a/b?"))
        self.assertIn("a/b?", str(cm.exception))


class RenderTests(McpCase):
    def test_render_waits_until_done_and_reports_progress(self):
        job = self.render()
        self.assertEqual(job["status"], "done")
        self.assertEqual(job["progress"], {"done": 2, "total": 2})
        self.assertGreater(job["episode_duration"], 0.9)
        self.assertEqual([l["speaker"] for l in job["lines"]], ["Maria", "James"])
        self.assertTrue(self.ctx.progress)
        self.assertEqual(self.ctx.progress[-1][:2], (2, 2))
        self.assertIn("save_episode", job["next"])

    def test_render_without_waiting_returns_the_job_id_and_a_hint(self):
        job = self.render(wait_seconds=0)
        self.assertIn(job["status"], ("queued", "rendering", "done"))
        self.assertTrue(job["id"])
        if job["status"] != "done":
            self.assertIn("get_job", job["next"])

    def test_render_voice_mapping(self):
        job = self.render(voices={"Maria": "narrator-2", "James": "narrator"})
        self.assertEqual([l["voice"] for l in job["lines"]], ["narrator-2", "narrator"])

    def test_render_in_an_unknown_voice_is_a_tool_error(self):
        with self.assertRaises(self.m.ToolError):
            self.render(voices={"Maria": "robot"})

    def test_get_job_unknown_is_a_tool_error(self):
        with self.assertRaises(self.m.ToolError):
            self.run_(self.m.get_job("nope", ctx=self.ctx))

    def test_unchecked_lines_are_pointed_out(self):
        job = self.render()  # the fake server has no listener
        self.assertEqual([l["words_checked"] for l in job["lines"]], [False, False])
        self.assertIn("not checked", job["next"])

    def test_checked_lines_carry_no_note(self):
        view = {"id": "a", "status": "done", "mode": "narration", "progress": {}, "lines": [
            {"n": 1, "speaker": None, "voice": "v", "text": "Hi.", "status": "done", "duration": 1.0,
             "seed": 1, "checked": True}]}
        out = self.m._summary(view)
        self.assertNotIn("words_checked", out["lines"][0])
        self.assertNotIn("not checked", out["next"])

    def test_retake_line_changes_the_seed(self):
        job = self.render()
        seed = job["lines"][0]["seed"]
        again = self.run_(self.m.retake_line(job["id"], 1, ctx=self.ctx, wait_seconds=30))
        self.assertEqual(again["status"], "done")
        self.assertNotEqual(again["lines"][0]["seed"], seed)

    def test_edit_line_changes_text(self):
        job = self.render()
        edited = self.run_(self.m.edit_line(job["id"], 2, ctx=self.ctx, text="We did it.", wait_seconds=30))
        self.assertEqual(edited["status"], "done")
        self.assertEqual(edited["lines"][1]["text"], "We did it.")

    def test_edit_line_needs_words(self):
        job = self.render()
        with self.assertRaises(self.m.ToolError):
            self.run_(self.m.edit_line(job["id"], 1, ctx=self.ctx, text=" "))


class JobManagementTests(McpCase):
    def test_list_jobs_shows_a_rendered_job(self):
        job = self.render()
        jobs = self.run_(self.m.list_jobs())["jobs"]
        mine = next(j for j in jobs if j["id"] == job["id"])
        self.assertEqual((mine["status"], mine["title"]), ("done", "Maria: So, we finally did it."))

    def test_delete_job_then_it_is_gone(self):
        job = self.render(wait_seconds=0)
        self.assertEqual(self.run_(self.m.delete_job(job["id"])), {"deleted": job["id"]})
        with self.assertRaises(self.m.ToolError):
            self.run_(self.m.get_job(job["id"], ctx=self.ctx))
        with self.assertRaises(self.m.ToolError):
            self.run_(self.m.delete_job(job["id"]))

    def test_set_gap_lengthens_the_episode_and_shows_in_lines(self):
        job = self.render()
        self.assertEqual([l["gap_after_ms"] for l in job["lines"]], [350, None])
        out = self.run_(self.m.set_gap(job["id"], 1, 1350))
        self.assertEqual(out["lines"][0]["gap_after_ms"], 1350)
        self.assertAlmostEqual(out["episode_duration"], job["episode_duration"] + 1.0, places=3)

    def test_set_gap_after_last_line_is_a_tool_error(self):
        job = self.render()
        with self.assertRaises(self.m.ToolError) as cm:
            self.run_(self.m.set_gap(job["id"], 2, 500))
        self.assertIn("no line after", str(cm.exception))


class WordCheckTests(McpCase):
    def test_check_try_and_cancel(self):
        out = self.run_(self.m.check_words("The cortex.", ctx=self.ctx, voice="narrator-2", again=True, wait_seconds=30))
        self.assertEqual(out["status"], "done")
        [w] = out["words"]
        self.assertEqual((w["word"], w["heard"], w["suggestion"]), ("cortex", "Cortez", "cor-tex"))
        self.assertEqual(w["tried"], ["kortex -> Cortez", "cor-tex -> right"])
        self.assertIn("set_pronunciation", out["next"])
        out = self.run_(self.m.try_spellings(out["id"], "cortex", ["kor tecks"], ctx=self.ctx, wait_seconds=30))
        self.assertEqual(out["words"][0]["tried"][-1], "kor tecks -> kor tecks")
        self.run_(self.m.cancel_word_check(out["id"]))
        with self.assertRaises(self.m.ToolError):
            self.run_(self.m.get_word_check(out["id"], ctx=self.ctx))

    def test_nothing_wrong(self):
        out = self.run_(self.m.check_words("The gametes.", ctx=self.ctx, again=True, wait_seconds=30))
        self.assertEqual((out["words"], out["progress"]), ([], {"done": 1, "total": 1}))
        self.assertIn("inside a sentence", out["next"])


class SaveTests(McpCase):
    def test_save_writes_files_and_never_overwrites(self):
        job = self.render()
        first = self.run_(self.m.save_episode(job["id"], formats=["wav", "srt"], name="Launch demo"))
        paths = [Path(p) for p in first["saved"]]
        self.assertEqual([p.name for p in paths], ["Launch demo.wav", "Launch demo.srt"])
        self.assertTrue(all(p.parent == self.save_dir and p.stat().st_size > 0 for p in paths))
        self.assertTrue(paths[0].read_bytes().startswith(b"RIFF"))
        self.assertIn("Maria:", paths[1].read_text())
        second = self.run_(self.m.save_episode(job["id"], formats=["wav"], name="Launch demo"))
        self.assertEqual(Path(second["saved"][0]).name, "Launch demo (2).wav")

    def test_save_default_name_folder_and_unsafe_name(self):
        job = self.render()
        out = Path(self.run_(self.m.save_episode(job["id"], formats=["srt"], name="../../evil/x"))["saved"][0])
        self.assertEqual(out.parent, self.save_dir)
        other = Path(tempfile.mkdtemp())
        try:
            out2 = Path(self.run_(self.m.save_episode(job["id"], formats=["srt"], folder=str(other)))["saved"][0])
            self.assertEqual(out2.parent, other)
            self.assertIn(job["id"], out2.name)
        finally:
            shutil.rmtree(other, ignore_errors=True)

    def test_save_unknown_format_is_a_tool_error(self):
        job = self.render()
        with self.assertRaises(self.m.ToolError) as cm:
            self.run_(self.m.save_episode(job["id"], formats=["ogg"]))
        self.assertIn("ogg", str(cm.exception))

    def test_save_before_done_is_a_tool_error_and_writes_nothing(self):
        async def still_rendering(method, path, body=None, *, raw=False):
            return {"id": "abc", "status": "rendering"}
        real = self.m._call
        self.m._call = still_rendering
        try:
            with self.assertRaises(self.m.ToolError) as cm:
                self.run_(self.m.save_episode("abc"))
        finally:
            self.m._call = real
        self.assertIn("rendering", str(cm.exception))
        self.assertEqual(list(self.save_dir.iterdir()), [])


class ProtocolTests(McpCase):
    """Start the script the way Claude does (stdio) and talk MCP to it."""

    def test_list_tools_and_call_preview_over_stdio(self):
        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        async def go():
            params = StdioServerParameters(command=sys.executable, args=[str(SCRIPT)],
                                           env={**os.environ, "MOSS_STUDIO_URL": self.url})
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as s:
                    init = await s.initialize()
                    tools = await s.list_tools()
                    res = await s.call_tool("preview_script", {"script": DIALOG})
                    bad = await s.call_tool("preview_script", {"script": "James [serious]: Hi.", "mode": "narration"})
                    return init, {t.name for t in tools.tools}, res, bad

        init, names, res, bad = self.run_(go())
        self.assertIn("no tones", (init.instructions or "").lower())
        self.assertEqual(names, {"list_pronunciations", "set_pronunciation", "remove_pronunciation",
                                 "preview_script", "render_episode", "get_job", "retake_line", "edit_line",
                                 "save_episode", "list_jobs", "delete_job", "set_gap",
                                 "list_voices", "check_words", "get_word_check", "try_spellings", "cancel_word_check"})
        self.assertFalse(res.is_error if hasattr(res, "is_error") else res.isError)
        self.assertIn("James", res.content[0].text)
        self.assertTrue(bad.is_error if hasattr(bad, "is_error") else bad.isError)
        self.assertIn("[serious]", bad.content[0].text)

    def test_render_over_stdio_sends_progress_and_returns_done(self):
        import json as _json
        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client
        seen = []

        async def on_progress(progress, total, message):
            seen.append((progress, total))

        async def go():
            params = StdioServerParameters(command=sys.executable, args=[str(SCRIPT)],
                                           env={**os.environ, "MOSS_STUDIO_URL": self.url})
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as s:
                    await s.initialize()
                    return await s.call_tool("render_episode", {"script": DIALOG,
                                                                "wait_seconds": 30}, progress_callback=on_progress)

        res = self.run_(go())
        self.assertFalse(res.is_error)
        job = _json.loads(res.content[0].text)
        self.assertEqual(job["status"], "done")
        self.assertIn((2, 2), seen)


if __name__ == "__main__":
    unittest.main()
