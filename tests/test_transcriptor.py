"""Pruebas unitarias de extractor, transcriber, whisper.cpp, run_logger, CLI y GUI."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import inspect
import io
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch
import wave
import zipfile

import faster_whisper

import gui
from main import (
    ScheduledJob,
    _format_rtf,
    _resolve_context_texts,
    build_parser,
    filter_scheduled_by_target,
    filter_scheduled_by_targets,
    load_target_videos_file,
    main,
)
from src.extractor import (
    DEFAULT_CHUNK_SIZE,
    VideoEntry,
    _build_ffmpeg_command,
    _extract_via_pipe,
    extract_audio_to_wav,
    is_moov_atom_error,
    list_zip_videos,
    sanitize_filename,
)
from src.run_logger import (
    RunLogger,
    append_log_line,
    create_default_log_path,
    read_stream_chunk,
)
from src.transcriber import (
    DEFAULT_CONTEXT_NOTE,
    DEFAULT_ELECTRONICA_PROMPT,
    TranscriptionResult,
    TranscriptSegment,
    WhisperTranscriber,
    _filter_supported_kwargs,
    build_vad_parameters,
    format_timestamp_srt,
    format_transcript_srt,
    format_transcript_txt,
    resolve_runtime_config,
)
from src.whisper_cpp_backend import (
    DEFAULT_SILERO_VAD_FILENAME,
    WhisperCppConfig,
    WhisperCppSetupError,
    WhisperCppTranscriber,
    build_whisper_cpp_command,
    build_whisper_cpp_env,
    diagnose_whisper_cpp_failure,
    get_vulkan_setup_status,
    get_wav_duration_seconds,
    parse_srt_content,
    parse_whisper_cpp_line,
    parse_whisper_cpp_timestamp,
    validate_model_language_compatibility,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _StrictRead1Pipe:
    """Stream simulado que entrega chunks cortos vía read1() y falla si alguien llama read()."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = list(chunks)
        self.read1_calls = 0
        self.closed = False

    def read1(self, size: int = 4096) -> bytes:
        self.read1_calls += 1
        assert size == 4096
        if not self._chunks:
            return b""
        return self._chunks.pop(0)

    def read(self, size: int = -1) -> bytes:  # pragma: no cover
        raise AssertionError("No debe usar .read(4096) bloqueante cuando .read1() está disponible")

    def close(self) -> None:
        self.closed = True


class TestProjectAssetsAndPipes(unittest.TestCase):
    def test_requirements_and_icon_and_optional_exe(self) -> None:
        req_lines = [
            ln.strip()
            for ln in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self.assertIn("faster-whisper>=1.1.0", req_lines)
        self.assertIn("av>=11,<19", req_lines)
        self.assertIn("customtkinter>=5.2.2", req_lines)
        self.assertEqual(len(req_lines), len(set(req_lines)))

        ico_path = PROJECT_ROOT / "assets" / "app_icon.ico"
        self.assertTrue(ico_path.is_file(), "Falta assets/app_icon.ico")
        ico_bytes = ico_path.read_bytes()
        id_reserved, id_type, id_count = struct.unpack_from("<HHH", ico_bytes, 0)
        self.assertEqual((id_reserved, id_type, id_count), (0, 1, 5))
        ico_dims: list[int] = []
        for i in range(id_count):
            w, h, _cc, _res, _planes, bpp, size_in_res, offset = struct.unpack_from(
                "<BBBBHHII", ico_bytes, 6 + i * 16
            )
            dim = 256 if w == 0 else w
            self.assertEqual(h, w)
            self.assertEqual(bpp, 32)
            self.assertGreater(size_in_res, 0)
            self.assertLessEqual(offset + size_in_res, len(ico_bytes))
            ico_dims.append(dim)
            if dim == 256:
                self.assertEqual(ico_bytes[offset : offset + 8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(ico_dims, [16, 32, 48, 64, 256])

        exe_path = PROJECT_ROOT / "TranscriptorClases.exe"
        if exe_path.is_file():
            self.assertEqual(exe_path.read_bytes()[:2], b"MZ")

        if sys.platform == "win32":
            self.assertTrue(gui.set_windows_app_user_model_id())

    def test_read_stream_chunk_uses_read1(self) -> None:
        pipe = _StrictRead1Pipe([b"linea corta 1\n", b"linea corta 2\n"])
        self.assertEqual(read_stream_chunk(pipe, 4096), b"linea corta 1\n")
        self.assertEqual(read_stream_chunk(pipe, 4096), b"linea corta 2\n")
        self.assertEqual(read_stream_chunk(pipe, 4096), b"")
        self.assertEqual(pipe.read1_calls, 3)


class TestExtractorAndRunLogger(unittest.TestCase):
    def test_ffmpeg_commands_moov_and_sanitization(self) -> None:
        self.assertEqual(DEFAULT_CHUNK_SIZE, 1024 * 1024)
        self.assertTrue(is_moov_atom_error("[mov,mp4 @ 0x1] moov atom not found"))
        self.assertFalse(is_moov_atom_error("Permission denied"))

        cmd_opus_part = _build_ffmpeg_command("ffmpeg", "pipe:0", Path("clase.opus.part"))
        self.assertEqual(cmd_opus_part[cmd_opus_part.index("-f") + 1], "ogg")

        cmd_wav_part = _build_ffmpeg_command(
            "ffmpeg", "pipe:0", Path("clase.wav.part"), audio_format="wav"
        )
        self.assertEqual(cmd_wav_part[cmd_wav_part.index("-f") + 1], "wav")
        self.assertIn("pcm_s16le", cmd_wav_part)
        self.assertIn("16000", cmd_wav_part)

        self.assertEqual(sanitize_filename("Clase 01: Intro/Test? "), "Clase 01_ Intro_Test_")
        self.assertEqual(sanitize_filename("CON"), "_CON")

        win_entry = VideoEntry(
            zip_member=r"Unidad 1\Subcarpeta\Clase 01 - Introducción.mp4",
            display_name="Clase 01 - Introducción",
            safe_name="Clase 01 - Introducción",
            extension=".mp4",
            file_size=1024,
        )
        self.assertEqual(win_entry.basename, "Clase 01 - Introducción.mp4")

    def test_run_logger_heartbeat_and_dump_req(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            log_file = create_default_log_path(d, include_pid=True)
            self.assertEqual(log_file.parent, d / "logs")

            with RunLogger(
                log_path=log_file,
                watchdog_seconds=30,
                heartbeat_interval=0.25,
                dump_poll_interval=0.05,
                stall_console_seconds=60.0,
            ) as rl:
                rl.set_stage("transcribe", "Clase 01 - Amplificadores")
                rl.log("Mensaje de prueba con tildes: áéíóúñ")
                time.sleep(0.35)
                rl.dump_req_path.write_text("stop\n", encoding="utf-8")
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not rl.dump_done_path.is_file():
                    time.sleep(0.02)
                self.assertTrue(rl.dump_done_path.is_file())
                self.assertFalse(rl.dump_req_path.exists())

            self.assertFalse(log_file.with_name(f"{log_file.name}.dump_done").exists())
            log_text = log_file.read_text(encoding="utf-8")
            self.assertIn("Mensaje de prueba con tildes: áéíóúñ", log_text)
            self.assertIn("[STAGE] stage=transcribe | video=Clase 01 - Amplificadores", log_text)
            self.assertIn("[HEARTBEAT]", log_text)
            self.assertIn("=== DUMP DE BACKTRACE SOLICITADO AL DETENER ===", log_text)
            self.assertTrue("Thread " in log_text or "Current thread" in log_text)
            self.assertIn("=== FIN DUMP DE BACKTRACE ===", log_text)

            append_log_line(log_file, "Línea agregada desde GUI", prefix="GUI")
            self.assertIn("[GUI] Línea agregada desde GUI", log_file.read_text(encoding="utf-8"))

    def test_zip_backslash_pipe_kill_and_target_videos_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            zp = d / "clases_win.zip"
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr(r"__MACOSX\._oculto.mp4", b"x")
                zf.writestr(r"carpeta\sub\Clase 01 - Introducción.mp4", b"video-data-1")
                zf.writestr(r"carpeta\sub\Clase 02 - Amplificación Óptima.mp4", b"video-data-2")
                zf.writestr(r"carpeta\sub\Clase 03 - MOSFET y BJT.mp4", b"video-data-3")
            vids = list_zip_videos(zp)
            self.assertEqual(
                [v.basename for v in vids],
                [
                    "Clase 01 - Introducción.mp4",
                    "Clase 02 - Amplificación Óptima.mp4",
                    "Clase 03 - MOSFET y BJT.mp4",
                ],
            )
            jobs_all = [ScheduledJob(zp, "zip", v, v.safe_name) for v in vids]
            self.assertEqual(len(filter_scheduled_by_target(jobs_all, "Clase 01 - Introducción.mp4")), 1)
            self.assertEqual(
                len(
                    filter_scheduled_by_targets(
                        jobs_all,
                        {"Clase 01 - Introducción.mp4", "Clase 03 - MOSFET y BJT.mp4"},
                    )
                ),
                2,
            )

            sel_file = d / "seleccion_clases.txt"
            sel_file.write_text(
                "\n# Comentario ignorado\n"
                "  Clase 01 - Introducción.mp4  \n\n"
                "Clase 02 - Amplificación Óptima.mp4\n"
                "# Otro comentario\n"
                "Clase Inexistente - Ñandú.mp4\n",
                encoding="utf-8",
            )
            self.assertEqual(
                load_target_videos_file(sel_file),
                [
                    "Clase 01 - Introducción.mp4",
                    "Clase 02 - Amplificación Óptima.mp4",
                    "Clase Inexistente - Ñandú.mp4",
                ],
            )

            out_multi = d / "out_multi"
            (out_multi / "transcripts").mkdir(parents=True)
            for v in vids[:2]:
                (out_multi / "transcripts" / f"{v.safe_name}.txt").write_text(
                    "ya lista", encoding="utf-8"
                )
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with (
                patch("main.check_ffmpeg_available", return_value="ffmpeg"),
                redirect_stdout(out_buf),
                redirect_stderr(err_buf),
            ):
                rc_multi = main(
                    [
                        str(zp),
                        "-o",
                        str(out_multi),
                        "--target-videos-file",
                        str(sel_file),
                        "--watchdog-seconds",
                        "0",
                    ]
                )
            self.assertEqual(rc_multi, 0)
            self.assertTrue(sel_file.is_file())
            stdout_multi = out_buf.getvalue()
            self.assertIn("[WARN]", stdout_multi)
            self.assertIn("Clase Inexistente - Ñandú.mp4", stdout_multi)
            self.assertIn("[FILTRO] 2 de 3 video(s) seleccionados", stdout_multi)
            self.assertNotIn("Clase 03 - MOSFET y BJT", stdout_multi)

            # 0 matches -> rc == 1 + fatal_error
            sel_none = d / "seleccion_ninguno.txt"
            sel_none.write_text("No Existe 1.mp4\nNo Existe 2.mp4\n", encoding="utf-8")
            out_none_buf = io.StringIO()
            err_none_buf = io.StringIO()
            with (
                patch("main.check_ffmpeg_available", return_value="ffmpeg"),
                redirect_stdout(out_none_buf),
                redirect_stderr(err_none_buf),
            ):
                rc_none = main(
                    [
                        str(zp),
                        "-o",
                        str(d / "out_none"),
                        "--target-videos-file",
                        str(sel_none),
                        "--gui-events",
                        "--watchdog-seconds",
                        "0",
                    ]
                )
            self.assertEqual(rc_none, 1)
            self.assertIn("Clase 01 - Introducción.mp4", err_none_buf.getvalue())
            self.assertIn('"type": "fatal_error"', out_none_buf.getvalue())

            # Missing file -> rc == 1 + fatal_error
            out_miss_buf = io.StringIO()
            err_miss_buf = io.StringIO()
            with (
                patch("main.check_ffmpeg_available", return_value="ffmpeg"),
                redirect_stdout(out_miss_buf),
                redirect_stderr(err_miss_buf),
            ):
                rc_miss = main(
                    [
                        str(zp),
                        "-o",
                        str(d / "out_miss"),
                        "--target-videos-file",
                        str(d / "no_existe_lista.txt"),
                        "--gui-events",
                        "--watchdog-seconds",
                        "0",
                    ]
                )
            self.assertEqual(rc_miss, 1)
            self.assertIn('"type": "fatal_error"', out_miss_buf.getvalue())

            # Empty/comments-only file -> rc == 1
            sel_empty = d / "seleccion_vacia.txt"
            sel_empty.write_text("\n# solo comentario\n   \n", encoding="utf-8")
            err_empty_buf = io.StringIO()
            with (
                patch("main.check_ffmpeg_available", return_value="ffmpeg"),
                redirect_stderr(err_empty_buf),
            ):
                rc_empty = main(
                    [
                        str(zp),
                        "-o",
                        str(d / "out_empty"),
                        "--target-videos-file",
                        str(sel_empty),
                        "--watchdog-seconds",
                        "0",
                    ]
                )
            self.assertEqual(rc_empty, 1)
            self.assertIn("no contiene ningún nombre", err_empty_buf.getvalue())

            # inspect_input_path + get_ready_basenames
            insp = gui.inspect_input_path(zp)
            self.assertEqual(len(insp.items), 3)
            self.assertEqual([it.basename for it in insp.items], insp.video_basenames)
            (out_multi / "transcripts" / f"{vids[2].safe_name}.txt").write_bytes(b"")
            self.assertEqual(
                gui.get_ready_basenames(insp.items, out_multi),
                {
                    "Clase 01 - Introducción.mp4",
                    "Clase 02 - Amplificación Óptima.mp4",
                },
            )

            # Pipe kill + unlink on KeyboardInterrupt
            pipe_opus = d / "pipe_interrupt.opus"
            pipe_part = pipe_opus.with_name(f"{pipe_opus.name}.part")
            fake_proc = MagicMock()
            fake_proc.stdin = MagicMock()
            fake_proc.stdin.write.side_effect = KeyboardInterrupt()
            fake_proc.stderr = io.BytesIO(b"")
            fake_proc.poll.return_value = None
            events: list[str] = []
            fake_proc.kill.side_effect = lambda: events.append("kill")
            fake_proc.wait.side_effect = lambda timeout=None: events.append("wait") or -9
            with self.assertRaises(KeyboardInterrupt):
                with patch(
                    "src.extractor.subprocess.Popen",
                    side_effect=lambda *a, **kw: (pipe_part.write_bytes(b"p"), fake_proc)[1],
                ):
                    _extract_via_pipe(zp, vids[0], pipe_opus, "ffmpeg", DEFAULT_CHUNK_SIZE)
            self.assertEqual(events, ["kill", "wait"])
            self.assertFalse(pipe_part.exists())


class TestTranscriberAndFormatting(unittest.TestCase):
    def test_sequential_and_batched_inference_pipeline(self) -> None:
        self.assertEqual(
            build_vad_parameters(),
            {"min_silence_duration_ms": 600, "speech_pad_ms": 200},
        )
        bip_sig = inspect.signature(faster_whisper.BatchedInferencePipeline.transcribe)
        self.assertEqual(
            _filter_supported_kwargs(
                faster_whisper.BatchedInferencePipeline.transcribe,
                {"batch_size": 8, "initial_prompt": "MOSFET", "arg_inexistente": 123},
            ),
            {"batch_size": 8, "initial_prompt": "MOSFET"},
        )

        fake_info = MagicMock(language="es", language_probability=0.98, duration=120.0)
        fake_seg = MagicMock(start=1.0, end=5.0, text=" Amplificador diferencial MOSFET ")
        fake_model = MagicMock()
        fake_model.transcribe = MagicMock(return_value=(iter([fake_seg]), fake_info))
        transcriber = object.__new__(WhisperTranscriber)
        transcriber.runtime = resolve_runtime_config("cpu", "int8", "small", batch_size=0)
        transcriber._model = fake_model
        transcriber._batched_pipeline = None

        tr_seq = transcriber.transcribe(
            audio_path=Path("fake.opus"),
            language="es",
            beam_size=2,
            batch_size=0,
            vad_min_silence_ms=700,
            vad_speech_pad_ms=250,
            condition_on_previous_text=False,
            initial_prompt="  MOSFET BJT CMRR  ",
        )
        self.assertEqual(tr_seq.segments[0].text, "Amplificador diferencial MOSFET")

        fake_bip_instance = MagicMock()
        captured_bip_kwargs: dict[str, object] = {}

        def real_sig_bip_transcribe(audio: object, **kwargs: object) -> tuple[object, object]:
            bip_sig.bind(object(), audio, **kwargs)
            captured_bip_kwargs.update(kwargs)
            return iter([fake_seg]), fake_info

        fake_bip_instance.transcribe = real_sig_bip_transcribe
        with patch("faster_whisper.BatchedInferencePipeline", return_value=fake_bip_instance):
            transcriber.transcribe(
                audio_path=Path("fake.opus"),
                language="es",
                beam_size=1,
                batch_size=8,
                vad_min_silence_ms=500,
                vad_speech_pad_ms=250,
                condition_on_previous_text=False,
                initial_prompt=DEFAULT_ELECTRONICA_PROMPT,
            )
        self.assertEqual(captured_bip_kwargs["batch_size"], 8)
        self.assertEqual(captured_bip_kwargs["initial_prompt"], DEFAULT_ELECTRONICA_PROMPT)

    def test_formatting_and_cli_context_resolution(self) -> None:
        self.assertEqual(format_timestamp_srt(3661.9996), "01:01:02,000")
        res = TranscriptionResult(
            [
                TranscriptSegment(0.5, 5.0, "Hola a todos."),
                TranscriptSegment(30.0, 40.0, "Seguimos."),
                TranscriptSegment(65.0, 72.0, "Nuevo bloque."),
            ],
            "es",
            0.992,
            100.0,
            25.0,
        )
        self.assertEqual(res.rtf, 0.25)
        self.assertEqual(_format_rtf(25.0, 100.0), "0.25x")
        blk_with_note = format_transcript_txt(
            "Clase 01", res, "block", 60, context_note=DEFAULT_CONTEXT_NOTE
        )
        self.assertIn(
            f"# Clase 01\nIdioma detectado: es (99.2%)\n\n{DEFAULT_CONTEXT_NOTE}\n\n[00:00:00]",
            blk_with_note,
        )
        self.assertIn(
            "1\n00:00:00,500 --> 00:00:05,000\nHola a todos.",
            format_transcript_srt(res.segments),
        )

        p = build_parser()
        a_def = p.parse_args(["c.zip", "--use-default-electronics-context"])
        self.assertEqual(
            _resolve_context_texts(a_def),
            (DEFAULT_ELECTRONICA_PROMPT, DEFAULT_CONTEXT_NOTE),
        )
        self.assertEqual(a_def.watchdog_seconds, 90)
        self.assertIsNone(a_def.log_file)
        a_nonote = p.parse_args(["c.zip", "--use-default-electronics-context", "--no-context-note"])
        self.assertEqual(_resolve_context_texts(a_nonote), (DEFAULT_ELECTRONICA_PROMPT, None))


class TestWhisperCppBackend(unittest.TestCase):
    def test_parsing_diagnostics_and_env(self) -> None:
        self.assertAlmostEqual(parse_whisper_cpp_timestamp("01:02:03.450"), 3723.45, places=6)
        seg_vk = parse_whisper_cpp_line(
            "[00:01:12.500 --> 00:01:18.250]   Amplificador diferencial MOSFET  "
        )
        self.assertIsNotNone(seg_vk)
        assert seg_vk is not None
        self.assertEqual(seg_vk.text, "Amplificador diferencial MOSFET")
        self.assertEqual(len(parse_srt_content("1\n00:00:01,000 --> 00:00:04,500\nLinea 1\n")), 1)

        with self.assertRaises(WhisperCppSetupError) as ctx:
            validate_model_language_compatibility(Path("models/ggml-small.en.bin"), "es")
        self.assertIn("[FOREIGN]", str(ctx.exception))
        self.assertIn(".en.bin", str(ctx.exception))
        validate_model_language_compatibility(Path("models/ggml-small.en.bin"), "en")

        for dll_code in (3221225781, -1073741515):
            diag = diagnose_whisper_cpp_failure(dll_code, "")
            self.assertIn("0xC0000135", diag)
            self.assertIn("Microsoft.VCRedist.2015+.x64", diag)

        vk_crash = diagnose_whisper_cpp_failure(-1073741819, "ggml_vk: device lost")
        self.assertIn("--whisper-cpp-disable-f16", vk_crash)
        self.assertIn("FPS Monitor", vk_crash)

        env_safe = build_whisper_cpp_env(disable_coopmat=True, disable_f16=True)
        self.assertEqual(env_safe["GGML_VK_DISABLE_COOPMAT"], "1")
        self.assertEqual(env_safe["GGML_VK_DISABLE_F16"], "1")
        env_fast = build_whisper_cpp_env(disable_coopmat=False, disable_f16=False)
        self.assertNotIn("GGML_VK_DISABLE_COOPMAT", env_fast)
        self.assertNotIn("GGML_VK_DISABLE_F16", env_fast)

    def test_vulkan_transcriber_read1_and_cli_en_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            tools_dir = d / "tools" / "whisper_cpp"
            tools_dir.mkdir(parents=True)
            fake_bin = tools_dir / "whisper-cli.exe"
            fake_bin.write_bytes(b"exe")
            (tools_dir / "ggml-vulkan.dll").write_bytes(b"dll")

            models_dir = d / "models"
            models_dir.mkdir(parents=True)
            fake_model_bin = models_dir / "ggml-large-v3-turbo-q5_0.bin"
            fake_model_bin.write_bytes(b"ggml")
            fake_en_bin = models_dir / "ggml-small.en.bin"
            fake_en_bin.write_bytes(b"ggml-en")
            fake_vad_bin = models_dir / DEFAULT_SILERO_VAD_FILENAME
            fake_vad_bin.write_bytes(b"vad")

            st_full = get_vulkan_setup_status(d, "large-v3-turbo-q5_0")
            self.assertTrue(st_full.binary_ok and st_full.model_ok and st_full.vad_ok)

            real_wav = d / "tone.wav"
            with wave.open(str(real_wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\x00\x00" * 32000)
            self.assertAlmostEqual(get_wav_duration_seconds(real_wav), 2.0, places=6)

            vk_cfg = WhisperCppConfig(
                binary_path=fake_bin,
                model_path=fake_model_bin,
                model_name="ggml-large-v3-turbo-q5_0",
                cpu_threads=6,
                beam_size=1,
                best_of=1,
                suppress_nst=True,
                vad_enabled=True,
                vad_model_path=fake_vad_bin,
                no_flash_attn=True,
                disable_coopmat=True,
                disable_f16=False,
            )
            vk_pipe = _StrictRead1Pipe(
                [b"[00:00:00.500 --> 00:00:01.800] Amplificador MOSFET\n"]
            )
            fake_vk_proc = MagicMock()
            fake_vk_proc.stdout = vk_pipe
            fake_vk_proc.poll.return_value = 0
            fake_vk_proc.wait.return_value = 0

            vk_progress: list[tuple[float, float]] = []
            vk_lines: list[str] = []
            with (
                patch("src.whisper_cpp_backend.binary_supports_flag", return_value=True),
                patch("src.whisper_cpp_backend.subprocess.Popen", return_value=fake_vk_proc),
            ):
                vk_res = WhisperCppTranscriber(vk_cfg).transcribe(
                    real_wav,
                    language="es",
                    progress_callback=lambda c, t: vk_progress.append((c, t)),
                    on_output_line=vk_lines.append,
                )
            self.assertGreaterEqual(vk_pipe.read1_calls, 2)
            self.assertEqual(len(vk_res.segments), 1)
            self.assertEqual(vk_res.segments[0].text, "Amplificador MOSFET")
            self.assertEqual(vk_progress, [(1.8, 2.0)])
            self.assertEqual(len(vk_lines), 1)

            vk_cmd = build_whisper_cpp_command(
                config=vk_cfg,
                wav_path=real_wav,
                output_prefix=d / "out",
                language="es",
                initial_prompt="MOSFET",
                condition_on_previous_text=False,
                probe_help=False,
            )
            self.assertEqual(vk_cmd[vk_cmd.index("-bo") + 1], "1")
            self.assertIn("-sns", vk_cmd)
            self.assertIn("--vad", vk_cmd)
            self.assertIn("-nfa", vk_cmd)

            solo_mp4 = d / "Clase Suelta - Álgebra.mp4"
            solo_mp4.write_bytes(b"mp4")
            wav_out = d / "audio_wav" / "solo.wav"

            def fake_run_wav(cmd: list[str], **kwargs: object) -> MagicMock:
                self.assertIs(kwargs.get("stdin"), subprocess.DEVNULL)
                Path(cmd[-1]).write_bytes(b"RIFF-fake-wav")
                return MagicMock(returncode=0, stderr=b"")

            with patch("src.extractor.subprocess.run", side_effect=fake_run_wav):
                self.assertEqual(extract_audio_to_wav(solo_mp4, wav_out, "ffmpeg").method, "direct")

            err_en = io.StringIO()
            out_dir_en = d / "out_en"
            with (
                patch("main.check_ffmpeg_available", return_value="ffmpeg"),
                redirect_stderr(err_en),
            ):
                rc_en = main(
                    [
                        str(solo_mp4),
                        "-o",
                        str(out_dir_en),
                        "--engine",
                        "whisper-cpp-vulkan",
                        "--whisper-cpp-bin",
                        str(fake_bin),
                        "--whisper-cpp-model",
                        str(fake_en_bin),
                        "--lang",
                        "es",
                        "--watchdog-seconds",
                        "0",
                    ]
                )
            self.assertEqual(rc_en, 1)
            self.assertIn("[FOREIGN]", err_en.getvalue())
            self.assertTrue(list((out_dir_en / "logs").glob("run_*.log")))


class TestGuiHelpersAndApp(unittest.TestCase):
    def test_pure_helpers_presets_and_build_cli_command(self) -> None:
        self.assertEqual(
            gui.get_presets_for_mode(gui.MODE_CPU),
            [
                "i9-10850KF Turbo (Recomendado)",
                "i9-10850KF Rápido (Base)",
                "i9-10850KF Calidad (Medium)",
            ],
        )
        self.assertEqual(
            gui.get_presets_for_mode(gui.MODE_AMD_VULKAN),
            [
                "GPU AMD RX 5600 XT Sweet Spot (Turbo q5_0)",
                "GPU AMD RX 5600 XT Rápido (small-q5_1)",
                "GPU AMD RX 5600 XT Turbo (Flash Attn ON)",
                "GPU AMD RX 5600 XT Estable (Safe Mode)",
            ],
        )
        self.assertEqual(gui.get_presets_for_mode(gui.MODE_NVIDIA_CUDA), ["GPU NVIDIA (CUDA)"])

        sample_items = [
            gui.DetectedVideoItem("Clase 01.mp4", "Clase 01", "Clase 01", "clases.zip", 1024),
            gui.DetectedVideoItem("Clase 02.mp4", "Clase 02", "Clase 02", "clases.zip", 2048),
            gui.DetectedVideoItem("Clase 18.mp4", "Clase 18", "Clase 18", "clases.zip", 4096),
        ]
        self.assertEqual(gui.format_collapsed_input_summary("", [], set()), "Sin entrada seleccionada")
        self.assertTrue(
            gui.format_collapsed_input_summary(
                "drive-download-20261218-002.zip",
                sample_items,
                {"Clase 01.mp4", "Clase 02.mp4", "Clase 18.mp4"},
            ).endswith("· 3/3 videos")
        )
        self.assertEqual(
            gui.format_collapsed_input_summary("clases.zip", sample_items, {"Clase 18.mp4"}),
            "clases.zip · 1/3: Clase 18",
        )
        self.assertEqual(
            gui.format_collapsed_engine_summary(
                gui.MODE_CPU, "faster-whisper", "small", 8, 2, 1, "salida_clases"
            ),
            "CPU · small · batch 8 · beam 2 · salida_clases",
        )
        self.assertEqual(
            gui.format_collapsed_engine_summary(
                gui.MODE_AMD_VULKAN,
                "whisper-cpp-vulkan",
                "large-v3-turbo-q5_0",
                0,
                1,
                1,
                "salida_clases",
            ),
            "GPU AMD Vulkan · large-v3-turbo-q5_0 · bs 1 · bo 1 · salida_clases",
        )

        cmd_with_log = gui.build_cli_command(
            gui.RunConfig(
                input_path=Path("clases.zip"),
                output_dir=Path("salida_clases"),
                target_videos_file=Path("tmp_sel.txt"),
                engine="whisper-cpp-vulkan",
                model="large-v3-turbo-q5_0",
                cpu_threads=6,
                beam_size=1,
                log_file=Path("salida_clases/logs/run_20261218_060000.log"),
            ),
            main_py=Path("main.py"),
            python_exe="python.exe",
        )
        self.assertIn("--log-file", cmd_with_log)
        self.assertTrue(
            cmd_with_log[cmd_with_log.index("--log-file") + 1].endswith("run_20261218_060000.log")
        )
        self.assertIn("--target-videos-file", cmd_with_log)
        self.assertEqual(cmd_with_log[cmd_with_log.index("--target-videos-file") + 1], "tmp_sel.txt")

    def test_gui_full_interaction_flow(self) -> None:
        cfg_tmp = tempfile.TemporaryDirectory()
        app: gui.TranscriberApp | None = gui.TranscriberApp(
            config_path=Path(cfg_tmp.name) / "config.json"
        )
        try:
            app.withdraw()
            self.assertTrue(app.notify_on_finish_var.get())
            app.notify_on_finish_var.set(False)
            if sys.platform == "win32":
                self.assertTrue(app._apply_app_icon())
                self.assertIsNotNone(app._icon_after_id)
            orig_dev_fg, _orig_dev_btn = app._option_menu_default_colors[app.device_menu]
            _orig_cmp_fg, orig_cmp_btn = app._option_menu_default_colors[app.compute_menu]
            orig_open_out_style = dict(app._open_out_default_style)
            orig_settings_toggle_style = dict(app._settings_toggle_default_style)

            self.assertEqual(
                list(app.preset_menu.cget("values")),
                gui.get_presets_for_mode(gui.MODE_CPU),
            )
            self.assertEqual(
                app.settings_collapsed_summary_var.get(),
                "CPU · small · batch 8 · beam 1 · salida_clases",
            )

            app._on_mode_changed(gui.MODE_AMD_VULKAN)
            self.assertEqual(
                list(app.preset_menu.cget("values")),
                gui.get_presets_for_mode(gui.MODE_AMD_VULKAN),
            )
            self.assertEqual(app.device_menu.cget("fg_color"), gui.DIMMED_OPTION_COLOR)
            self.assertEqual(app.compute_menu.cget("button_color"), gui.DIMMED_OPTION_COLOR)
            self.assertIn(
                "GPU AMD Vulkan · large-v3-turbo-q5_0 · bs 1 · bo 1",
                app.settings_collapsed_summary_var.get(),
            )

            fake_vk_ready = MagicMock(
                ready=True,
                vad_ok=True,
                format_compact=lambda: "Vulkan DLL: OK · whisper-cli+Vulkan: OK · Modelo ggml: OK · Silero VAD: OK",
            )
            fake_vk_missing = MagicMock(
                ready=False,
                vad_ok=False,
                format_compact=lambda: "Vulkan DLL: OK · whisper-cli+Vulkan: FALTA · Modelo ggml: FALTA · Silero VAD: FALTA",
            )
            app._vulkan_details_user_override = None
            with patch("ui.app.get_vulkan_setup_status", return_value=fake_vk_ready):
                app._refresh_vulkan_status()
            self.assertFalse(app._vulkan_details_visible)
            self.assertEqual(app.vulkan_details_frame.winfo_manager(), "")
            self.assertEqual(app.vk_details_toggle_btn.cget("text"), "▸ Opciones Vulkan")

            with patch("ui.app.get_vulkan_setup_status", return_value=fake_vk_missing):
                app._refresh_vulkan_status()
            self.assertTrue(app._vulkan_details_visible)
            self.assertEqual(app.vulkan_details_frame.winfo_manager(), "grid")
            self.assertEqual(app.vk_details_toggle_btn.cget("text"), "▾ Opciones Vulkan")

            with patch("ui.app.get_vulkan_setup_status", return_value=fake_vk_ready):
                app._refresh_vulkan_status()
            self.assertFalse(app._vulkan_details_visible)
            app._toggle_vulkan_details()
            self.assertTrue(app._vulkan_details_visible)
            self.assertEqual(app.vulkan_details_frame.winfo_manager(), "grid")

            # Collapsible cards preserve sub-panel visibility
            app._toggle_advanced()
            app._toggle_context()
            self.assertTrue(
                app._vulkan_visible
                and app._vulkan_details_visible
                and app._advanced_visible
                and app._context_visible
            )
            self.assertEqual(app.input_body.winfo_manager(), "grid")
            self.assertEqual(app.settings_body.winfo_manager(), "grid")

            app._toggle_input_card()
            self.assertTrue(app._input_collapsed)
            self.assertEqual(app.input_body.winfo_manager(), "")
            self.assertEqual(app.input_toggle_btn.cget("text"), "▸ 1. Entrada")

            app._toggle_settings_card()
            self.assertTrue(app._settings_collapsed)
            self.assertEqual(app.settings_body.winfo_manager(), "")
            self.assertEqual(app.settings_toggle_btn.cget("text"), "▸ 2. Motor y salida")
            self.assertEqual(app.compact_toggle_btn.cget("text"), "Expandir config")

            app._set_controls_locked(True)
            self.assertEqual(str(app.input_toggle_btn.cget("state")), "normal")
            self.assertEqual(str(app.settings_toggle_btn.cget("state")), "normal")
            self.assertEqual(str(app.compact_toggle_btn.cget("state")), "normal")
            app._toggle_compact_config()
            self.assertFalse(app._input_collapsed or app._settings_collapsed)
            self.assertEqual(app.compact_toggle_btn.cget("text"), "Compactar config")
            self.assertEqual(app.vulkan_frame.winfo_manager(), "grid")
            self.assertEqual(app.vulkan_details_frame.winfo_manager(), "grid")
            self.assertEqual(app.adv_frame.winfo_manager(), "grid")
            self.assertEqual(app.context_frame.winfo_manager(), "grid")
            app._set_controls_locked(False)
            app._toggle_vulkan_details()
            app._vulkan_details_user_override = None
            app._toggle_advanced()
            app._toggle_context()

            # Vertical geometry budget with both cards expanded + GPU AMD Vulkan + 15 videos
            fifteen_items = [
                gui.DetectedVideoItem(
                    f"Clase {i:02d}.mp4", f"Clase {i:02d}", f"Clase {i:02d}", "lote.zip", 1024
                )
                for i in range(1, 16)
            ]
            app._rebuild_video_checklist(fifteen_items)
            app.update_idletasks()
            non_console_req_h = app.winfo_reqheight() - app.console_card.winfo_reqheight()
            console_row_cfg = app.grid_rowconfigure(4)
            self.assertEqual(console_row_cfg["weight"], 1)
            self.assertGreaterEqual(console_row_cfg["minsize"], 180)
            self.assertLessEqual(non_console_req_h, 560)
            self.assertEqual(app.console_card.winfo_manager(), "grid")
            self.assertEqual(app.console_box.winfo_manager(), "grid")
            app._rebuild_video_checklist([])
            self.assertEqual(str(app.video_picker_btn.cget("state")), "disabled")

            app._on_mode_changed(gui.MODE_NVIDIA_CUDA)
            self.assertEqual(list(app.preset_menu.cget("values")), ["GPU NVIDIA (CUDA)"])
            self.assertEqual(app.device_menu.cget("fg_color"), orig_dev_fg)
            self.assertEqual(app.compute_menu.cget("button_color"), orig_cmp_btn)
            app._on_mode_changed(gui.MODE_CPU)
            self.assertEqual(
                list(app.preset_menu.cget("values")),
                gui.get_presets_for_mode(gui.MODE_CPU),
            )

            with tempfile.TemporaryDirectory() as tmp_gui:
                tmp_p = Path(tmp_gui)
                zp_gui = tmp_p / "lote_gui.zip"
                with zipfile.ZipFile(zp_gui, "w") as zf:
                    zf.writestr("Clase 01 - Introducción.mp4", b"v1")
                    zf.writestr("Clase 02 - Amplificadores.mp4", b"v2")
                    zf.writestr("Clase 03 - MOSFET.mp4", b"v3")

                out_a = tmp_p / "salida_a"
                out_b = tmp_p / "salida_b"
                (out_a / "transcripts").mkdir(parents=True)
                (out_b / "transcripts").mkdir(parents=True)
                (out_a / "transcripts" / "Clase 01 - Introducción.txt").write_text("ok", encoding="utf-8")
                (out_b / "transcripts" / "Clase 01 - Introducción.txt").write_text("ok", encoding="utf-8")
                (out_b / "transcripts" / "Clase 03 - MOSFET.txt").write_text("ok", encoding="utf-8")

                app.output_dir_var.set(str(out_a))
                app.input_path_var.set(str(zp_gui))
                insp_gui = gui.inspect_input_path(zp_gui)
                app._apply_inspection_result(app._inspect_seq, insp_gui)

                self.assertEqual(str(app.video_picker_btn.cget("state")), "normal")
                self.assertEqual(app.video_counter_var.get(), "3 / 3 seleccionados · 1 ya lista")
                self.assertEqual(
                    app.video_picker_btn_var.get(),
                    "3 / 3 videos seleccionados (1 ya lista)   ▾",
                )
                self.assertEqual(app.input_collapsed_summary_var.get(), "lote_gui.zip · 3/3 videos")

                # Floating popover + search filter preserving hidden checks
                self.assertTrue(app._open_video_picker())
                self.assertIsNotNone(app._video_picker_popup)
                assert app._video_picker_popup is not None
                self.assertTrue(app._video_picker_popup.winfo_exists())
                self.assertTrue(bool(app._video_picker_popup.overrideredirect()))
                self.assertEqual(len(app._video_row_checkboxes), 3)
                self.assertEqual(app._video_row_badges["Clase 01 - Introducción.mp4"].cget("text"), "✓ lista")
                self.assertEqual(app._video_row_badges["Clase 02 - Amplificadores.mp4"].cget("text"), "")

                app.video_filter_var.set("MOSFET")
                self.assertEqual(app._video_row_frames["Clase 03 - MOSFET.mp4"].winfo_manager(), "grid")
                self.assertEqual(app._video_row_frames["Clase 01 - Introducción.mp4"].winfo_manager(), "")
                app._video_row_vars["Clase 03 - MOSFET.mp4"].set(False)
                app._on_video_checkbox_toggled()
                app.video_filter_var.set("")
                self.assertEqual(app._video_row_frames["Clase 01 - Introducción.mp4"].winfo_manager(), "grid")
                self.assertEqual(
                    app._get_selected_basenames(),
                    ["Clase 01 - Introducción.mp4", "Clase 02 - Amplificadores.mp4"],
                )

                app._select_all_videos()
                cfg_all = app._collect_run_config()
                self.assertIsNone(cfg_all.target_video)
                self.assertIsNone(cfg_all.target_videos_file)

                app._select_pending_videos()
                self.assertEqual(
                    app._get_selected_basenames(),
                    ["Clase 02 - Amplificadores.mp4", "Clase 03 - MOSFET.mp4"],
                )

                app.output_dir_var.set(str(out_b))
                self.assertEqual(app._video_row_badges["Clase 03 - MOSFET.mp4"].cget("text"), "✓ lista")
                self.assertEqual(
                    app._get_selected_basenames(),
                    ["Clase 02 - Amplificadores.mp4", "Clase 03 - MOSFET.mp4"],
                )
                self.assertEqual(
                    app.video_picker_btn_var.get(),
                    "2 / 3 videos seleccionados (2 ya listas)   ▾",
                )

                app._close_video_picker()
                self.assertIsNone(app._video_picker_popup)

                cfg_sub = app._collect_run_config()
                self.assertIsNone(cfg_sub.target_video)
                self.assertIsNotNone(cfg_sub.target_videos_file)
                assert cfg_sub.target_videos_file is not None
                tmp_sel_path = cfg_sub.target_videos_file
                self.assertTrue(tmp_sel_path.is_file())
                self.assertEqual(
                    tmp_sel_path.read_text(encoding="utf-8").splitlines(),
                    ["Clase 02 - Amplificadores.mp4", "Clase 03 - MOSFET.mp4"],
                )

                app._video_row_vars["Clase 03 - MOSFET.mp4"].set(False)
                app._on_video_checkbox_toggled()
                self.assertIn(
                    "1 / 3 video seleccionado: Clase 02 - Amplificadores.mp4",
                    app.video_picker_btn_var.get(),
                )
                cfg_one = app._collect_run_config()
                self.assertEqual(cfg_one.target_video, "Clase 02 - Amplificadores.mp4")
                self.assertIsNone(cfg_one.target_videos_file)
                self.assertFalse(tmp_sel_path.exists())

                app._select_no_videos()
                with self.assertRaises(ValueError):
                    app._collect_run_config()

                app._select_all_videos()
                self.assertTrue(app._open_video_picker())
                app._set_controls_locked(True)
                self.assertIsNone(app._video_picker_popup)
                self.assertFalse(app._open_video_picker())
                self.assertEqual(str(app.video_picker_btn.cget("state")), "disabled")
                self.assertEqual(str(app.select_pending_btn.cget("state")), "disabled")
                app._set_controls_locked(False)
                self.assertEqual(str(app.video_picker_btn.cget("state")), "normal")

                # Auto-collapse + green highlight propagation + cleanup
                self.assertTrue(app.auto_collapse_var.get())
                app._video_row_vars["Clase 01 - Introducción.mp4"].set(False)
                app._on_video_checkbox_toggled()
                fake_started_proc = MagicMock()
                fake_started_proc.stdout = _StrictRead1Pipe([])
                fake_started_proc.wait.return_value = 0
                fake_started_proc.poll.return_value = 0
                with (
                    patch("ui.app.check_ffmpeg_available", return_value="ffmpeg"),
                    patch("ui.app.subprocess.Popen", return_value=fake_started_proc),
                ):
                    app._start_transcription()
                    if app._reader_thread is not None:
                        app._reader_thread.join(timeout=2.0)

                self.assertTrue(app._input_collapsed and app._settings_collapsed)
                created_tmp = app._target_videos_tmp_path
                self.assertIsNotNone(created_tmp)
                assert created_tmp is not None
                self.assertTrue(created_tmp.is_file())

                app._handle_gui_event({"type": "batch_start", "total": 2})
                app._handle_gui_event(
                    {
                        "type": "class_done",
                        "index": 1,
                        "total": 2,
                        "title": "Clase 02 - Amplificadores",
                        "duration": 60.0,
                        "completed": 1,
                    }
                )
                app._handle_gui_event(
                    {
                        "type": "batch_done",
                        "total": 2,
                        "succeeded": 1,
                        "skipped": 1,
                        "failed": 0,
                        "elapsed_seconds": 12.0,
                    }
                )
                app._handle_process_exit(0)
                self.assertFalse(created_tmp.exists())
                self.assertTrue(app._input_collapsed and app._settings_collapsed)
                self.assertTrue(app._output_highlight_active)
                self.assertEqual(app.open_out_btn.cget("border_width"), 2)
                self.assertEqual(app.settings_toggle_btn.cget("border_width"), 2)

                app._toggle_settings_card()
                self.assertEqual(
                    app.settings_toggle_btn.cget("border_width"),
                    orig_settings_toggle_style["border_width"],
                )
                self.assertEqual(app.open_out_btn.cget("border_width"), 2)

                opened_out_dirs: list[Path] = []
                with patch("ui.app._open_folder_in_explorer", side_effect=opened_out_dirs.append):
                    app._open_output_dir()
                self.assertFalse(app._output_highlight_active)
                self.assertEqual(
                    app.open_out_btn.cget("border_width"),
                    orig_open_out_style["border_width"],
                )
                self.assertEqual(opened_out_dirs, [out_b / "transcripts"])

                # setup_gpu does NOT highlight
                app._active_task_kind = "setup_gpu"
                app._stop_requested = False
                app._last_batch_succeeded = 0
                app._batch_total = 0
                app._handle_process_exit(0)
                self.assertFalse(app._output_highlight_active)

                # Manual stop with >= 1 completed class DOES highlight
                app._active_task_kind = "transcribe"
                app._stop_requested = True
                app._last_batch_succeeded = 1
                app._handle_process_exit(1)
                self.assertTrue(app._output_highlight_active)

                app.output_dir_var.set(str(out_a))
                self.assertFalse(app._output_highlight_active)

                # _read_process_output + Abrir logs
                gui_log = tmp_p / "logs" / "run_gui_test.log"
                short_pipe = _StrictRead1Pipe([b"Hola en vivo sin esperar 4096 bytes\n"])
                fake_gui_proc = MagicMock()
                fake_gui_proc.stdout = short_pipe
                fake_gui_proc.wait.return_value = 0
                app._read_process_output(fake_gui_proc, log_path=gui_log)
                self.assertGreaterEqual(short_pipe.read1_calls, 2)
                self.assertIn(
                    "Hola en vivo sin esperar 4096 bytes",
                    gui_log.read_text(encoding="utf-8"),
                )

                app.output_dir_var.set(str(tmp_p / "mi_salida"))
                opened_dirs: list[Path] = []
                with patch("ui.app._open_folder_in_explorer", side_effect=opened_dirs.append):
                    app._open_logs_dir()
                self.assertEqual(opened_dirs, [tmp_p / "mi_salida" / "logs"])
                self.assertTrue((tmp_p / "mi_salida" / "logs").is_dir())

                # Spinner elapsed retention
                app._is_running = True
                app._active_task_kind = "transcribe"
                app._start_activity_spinner()
                self.assertTrue(app.console_activity_var.get().startswith(gui.SPINNER_FRAMES[0]))
                app._is_running = False
                app._stop_activity_spinner("done", elapsed_seconds=431.0)
                self.assertEqual(app.console_activity_var.get(), "● Listo · 00:07:11")
                app._stop_activity_spinner("stopped", elapsed_seconds=135.0)
                self.assertEqual(app.console_activity_var.get(), "● Detenido · 00:02:15")
                app._stop_activity_spinner("error", elapsed_seconds=42.0)
                self.assertEqual(app.console_activity_var.get(), "● Error · 00:00:42")
                app._stop_activity_spinner("idle")
                self.assertEqual(app.console_activity_var.get(), "")

                # _on_close_window cleans up both open popover and subset temp file
                app._set_cards_collapsed(False)
                self.assertTrue(app._open_video_picker())
                app._video_row_vars["Clase 01 - Introducción.mp4"].set(True)
                app._video_row_vars["Clase 02 - Amplificadores.mp4"].set(True)
                app._video_row_vars["Clase 03 - MOSFET.mp4"].set(False)
                cfg_close = app._collect_run_config()
                close_tmp = cfg_close.target_videos_file
                self.assertIsNotNone(close_tmp)
                assert close_tmp is not None
                self.assertTrue(close_tmp.is_file())
                app._on_close_window()
                self.assertIsNone(app._video_picker_popup)
                self.assertFalse(close_tmp.exists())
                app = None
        finally:
            if app is not None:
                app._on_close_window()
            cfg_tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
