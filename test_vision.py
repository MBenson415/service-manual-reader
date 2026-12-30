import base64
import importlib.util
import json
import plistlib
import tempfile
import unittest
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pymupdf
from PIL import Image, ImageDraw, ImageStat

import mouser_client
import ocr_engine
from schematic_imaging import (
    add_coordinate_grid,
    align_bottom_photo,
    classify_scan,
    create_alignment_comparison,
    crop_aligned_quadrants,
    despeckle_bitonal,
    detect_content_bbox,
    encode_board_photo_for_vision,
    encode_image_for_vision,
    enhance_pcb_copper,
    estimate_skew,
    load_board_photo,
    map_bbox_from_rotated,
    map_bbox_to_rotated,
    normalize_flip_axis,
    normalize_illumination,
    preprocess_image,
    rotate_image_cw,
)
from schematic_renderer import (
    rasterize_schematic_svg,
    render_schematic_svg,
)
import convert


spec = importlib.util.spec_from_file_location(
    "manual_server", Path(__file__).parent / "mcp-server" / "main.py",
)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


class TileTests(unittest.TestCase):
    def test_overlap_and_remainder_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "schematic.png"
            image = Image.new("L", (101, 103), 255)
            image.paste(0, (100, 102, 101, 103))
            image.save(path)
            tiles = server._crop_image_tiles(path, (2, 2), enhance=False)
            decoded = [Image.open(BytesIO(base64.b64decode(data))) for data, _ in tiles]
            self.assertEqual([tile.size for tile in decoded], [(53, 54), (54, 54), (53, 55), (54, 55)])
            self.assertLess(decoded[-1].getpixel((53, 54)), 60)

    def test_invalid_grid_and_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "schematic.png"
            Image.new("L", (10, 10)).save(path)
            for grid, overlap in [((0, 2), 0.1), ((11, 2), 0.1), ((2, 2), -0.1), ((2, 2), 1)]:
                with self.subTest(grid=grid, overlap=overlap), self.assertRaises(ValueError):
                    server._crop_image_tiles(path, grid, overlap)


class ManualFixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.manual = self.root / "manual"
        self.manual.mkdir()
        self.schematic = self.manual / "board-schematic-p001.png"
        self.parts = self.manual / "board-parts-p002.png"
        for image in (self.schematic, self.parts):
            Image.new("L", (300, 300), 255).save(image)
        (self.manual / "01-schematic.md").write_text("# AWH-046\n![board]({})".format(self.schematic.name))
        (self.manual / "02-parts-list.md").write_text("# AWH-046\n![parts]({})".format(self.parts.name))
        self.patches = [patch.object(server, "MANUALS_DIR", self.root),
                        patch.object(server, "VISION_MODEL", "test-base-model"),
                        patch.object(server, "HARD_VISION_MODEL", "test-hard-model"),
                        patch.object(server, "ANALYSIS_MODEL", "test-analysis-model"),
                        patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key", "SCHEMATIC_MAX_HARD_CALLS": "2"}),
                        patch("sys.stderr", new=StringIO())]
        for context in self.patches:
            context.start()
            self.addCleanup(context.stop)

class CrossCheckTests(ManualFixture):
    def test_stalled_pass_escalates_and_persists_reusable_readings(self):
        existing = {"components": [{"designator": "R101", "value": "4.7k"}], "nets": [{"id": "GND"}]}
        server._save_circuit_json(self.manual, "AWH-046", existing)

        def vision(client, images, prompt, max_tokens=4096, model=None):
            if prompt.startswith("Extract component"):
                return "R101\nR102"
            return "R101\nR102" if model == server.HARD_VISION_MODEL else "R10?"

        with patch.object(server, "_vision_call", side_effect=vision) as call:
            report = server.cross_check_schematic("manual", "AWH-046")
        self.assertIn("100%", report)
        hard_calls = [entry for entry in call.call_args_list if entry.kwargs.get("model") == server.HARD_VISION_MODEL]
        self.assertEqual(len(hard_calls), 1)
        self.assertEqual(len(hard_calls[0].args[1]), 2)
        saved = server._load_circuit_json(self.manual, "AWH-046")
        self.assertEqual(saved["components"], existing["components"])
        self.assertEqual(saved["nets"], existing["nets"])
        self.assertEqual(saved["schematicReadings"]["designators"]["R101"]["status"], "confirmed")
        with patch.object(server, "_vision_call") as call, patch.dict("os.environ", {"ANTHROPIC_API_KEY": ""}):
            cached_report = server.cross_check_schematic("manual", "AWH-046")
        call.assert_not_called()
        self.assertIn("Reused 2 cached confirmed labels", cached_report)
        with patch.object(server, "_vision_call", return_value="R101\nR102") as call:
            server.cross_check_schematic("manual", "AWH-046", refresh=True)
        self.assertGreater(call.call_count, 0)

    def test_native_labels_skip_schematic_vision(self):
        metadata = {"version": 1, "image_sha256": server._source_fingerprints([self.schematic])[self.schematic.name],
                    "words": [{"text": "R101", "visible": True, "bbox": [0.1, 0.1, 0.2, 0.2]}]}
        self.schematic.with_suffix(".text.json").write_text(json.dumps(metadata))
        with patch.object(server, "_vision_call", return_value="R101") as call:
            report = server.cross_check_schematic("manual", "AWH-046")
        self.assertEqual(call.call_count, 1)
        self.assertIn("100%", report)

    def test_uncertainty_never_counts_as_confirmed_and_budget_is_enforced(self):
        def vision(client, images, prompt, max_tokens=4096, model=None):
            return "R101" if prompt.startswith("Extract component") else "R101?"
        with patch.object(server, "_vision_call", side_effect=vision) as call:
            report = server.cross_check_schematic("manual", "AWH-046")
        hard_calls = [entry for entry in call.call_args_list if entry.kwargs.get("model") == server.HARD_VISION_MODEL]
        self.assertEqual(len(hard_calls), 2)
        self.assertIn("Final coverage: **0%**", report)
        saved = server._load_circuit_json(self.manual, "AWH-046")
        self.assertEqual(saved["schematicReadings"]["designators"]["R101"]["status"], "uncertain")


    def test_partial_parts_list_is_not_reused(self):
        with patch.object(server, "_vision_call", side_effect=["R101\nR10?", "R101"]):
            report = server.cross_check_schematic("manual", "AWH-046")
        self.assertIn("coverage is provisional", report)
        with patch.object(server, "_vision_call", return_value="R101") as call:
            server.cross_check_schematic("manual", "AWH-046")
        self.assertEqual(call.call_count, 2)


class NetlistTests(ManualFixture):
    def test_netlist_reuses_labels_escalates_uncertain_connections_and_preserves_cache(self):
        with patch.object(server, "_vision_call", return_value="R101\nR102"):
            server.cross_check_schematic("manual", "AWH-046")

        def vision(client, images, prompt, max_tokens=4096, model=None):
            if model == server.HARD_VISION_MODEL:
                return "R102 p1_n1 GND 100"
            if prompt.startswith("You are an expert"):
                self.assertIn("Prior label readings", prompt)
                return "R101 VCC n1 4700\nR102 n1? GND 100"
            return "R102 n9 GND 100"

        with patch.object(server, "_vision_call", side_effect=vision) as call:
            report = server.generate_netlist("manual", "AWH-046")
        self.assertIn("Final coverage: **100%**", report)
        hard_calls = [entry for entry in call.call_args_list if entry.kwargs.get("model") == server.HARD_VISION_MODEL]
        self.assertEqual(len(hard_calls), 1)
        self.assertEqual(len(hard_calls[0].args[1]), 3)
        saved = server._load_circuit_json(self.manual, "AWH-046")
        self.assertEqual(len(saved["components"]), 2)
        self.assertIn("schematicReadings", saved)
        shared = next(net for net in saved["nets"] if net["id"] == "p1_n1")
        self.assertEqual(len(shared["connectedPins"]), 2)
        self.assertTrue(all(pin["netID"] for component in saved["components"] for pin in component["pins"]))

    def test_uncertain_connections_do_not_count_or_save(self):
        entries, netted = server._parse_spice_lines("R101 n1? GND 100\nR102 n2 GND 200?")
        self.assertFalse(netted)
        self.assertFalse(server._resolved_designators(entries))
        with patch.object(server, "_vision_call", return_value="R101 n1? GND 100"):
            report = server.generate_netlist("manual", "AWH-046")
        self.assertIn("* UNRESOLVED:", report)
        self.assertIsNone(server._load_circuit_json(self.manual, "AWH-046"))

    def test_pin_names_override_component_array_order(self):
        circuit = {"components": [{"designator": "Q101", "pins": [{"id": "B"}, {"id": "C"}, {"id": "E"}]}]}
        entries, _ = server._parse_spice_lines("Q101 VCC IN GND NPN")
        updated = server._spice_to_circuit_json(entries, circuit)
        self.assertEqual({pin["id"]: pin["netID"] for pin in updated["components"][0]["pins"]},
                         {"C": "VCC", "B": "IN", "E": "GND"})
        self.assertNotIn("netID", circuit["components"][0]["pins"][0])

    def test_save_false_leaves_existing_json_unchanged(self):
        path = server._save_circuit_json(self.manual, "AWH-046", {"components": [], "nets": [], "custom": "keep"})
        before = path.read_bytes()
        with patch.object(server, "_vision_call", return_value="R101 VCC GND 100"):
            report = server.generate_netlist("manual", "AWH-046", save_json=False)
        self.assertIn("R101 VCC GND 100", report)
        self.assertEqual(path.read_bytes(), before)


class RetryAndCacheTests(unittest.TestCase):
    def test_hard_budget_can_be_disabled_or_bounded(self):
        for value, expected in [("0", 0), ("-1", 0), ("50", 20), ("invalid", 4)]:
            with self.subTest(value=value), patch.dict("os.environ", {"SCHEMATIC_MAX_HARD_CALLS": value}):
                self.assertEqual(server._hard_call_budget(), expected)

    def test_model_override_and_truncated_responses(self):
        client = Mock()
        client.messages.create.return_value = SimpleNamespace(
            stop_reason="end_turn", content=[SimpleNamespace(type="text", text="R101")],
        )
        self.assertEqual(server._vision_call(client, [], "read", model="hard-model"), "R101")
        self.assertEqual(client.messages.create.call_args.kwargs["model"], "hard-model")
        client.messages.create.return_value.stop_reason = "max_tokens"
        with self.assertRaises(ValueError):
            server._vision_call(client, [], "read")

    def test_cache_invalidates_changed_sources_and_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "schematic.png"
            Image.new("L", (100, 100), 255).save(path)
            cache = {
                "version": 1, "schematicImages": [path.name], "settings": server._reading_settings(),
                "sources": server._source_fingerprints([path]), "designators": {"R101": {"status": "confirmed"}},
            }
            circuit = {"components": [], "schematicReadings": cache}
            self.assertEqual(server._cached_readings(circuit, [path]), cache)
            with patch.object(server, "VISION_MODEL", "different"):
                self.assertEqual(server._cached_readings(circuit, [path]), {})
            Image.new("L", (100, 100), 0).save(path)
            self.assertEqual(server._cached_readings(circuit, [path]), {})

    def test_crops_target_cached_locations_and_keep_raw_variant(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "schematic.png"
            Image.new("L", (300, 300), 255).save(path)
            readings = {"R101": {"evidence": [{"image": path.name, "bbox": [0.1, 0.1, 0.2, 0.2]}]}}
            tiles = list(server._refinement_tiles(path, (3, 3), {"R101"}, readings, hard=True))
            self.assertEqual(len(tiles), 1)
            self.assertEqual(tiles[0][0], 0)
            self.assertEqual(len(tiles[0][1]), 2)


class TextEvidenceTests(unittest.TestCase):
    def test_convert_mixed_manual_to_default_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf = root / "Mixed Manual.pdf"
            with pymupdf.open() as document:
                page = document.new_page(width=300, height=200)
                page.insert_text((20, 40), "R101 4.7k C102 100u")
                page.insert_text((20, 60), "Power Amplifier Assembly (AWH-046)")
                page = document.new_page(width=300, height=200)
                image = Image.new("L", (300, 200), 210)
                drawing = ImageDraw.Draw(image)
                drawing.line((20, 100, 280, 100), fill=160, width=2)
                buffer = BytesIO()
                image.save(buffer, format="PNG")
                page.insert_image(page.rect, stream=buffer.getvalue())
                document.set_toc([[1, "Power Amplifier Assembly (AWH-046)", 1],
                                  [1, "Parts List (AWH-046)", 2]])
                document.save(pdf)
            with patch.object(convert, "DEFAULT_OUTPUT_DIR", root / "Schematics"), redirect_stdout(StringIO()):
                convert.convert_pdf(str(pdf))
            output = root / "Schematics" / "mixed-manual"
            self.assertTrue((output / "_index.md").exists())
            self.assertEqual(len(list(output.glob("*.png"))), 2)
            metadata = [json.loads(path.read_text()) for path in sorted(output.glob("*.text.json"))]
            self.assertEqual(len(metadata), 2)
            self.assertEqual(sorted(bool(item["words"]) for item in metadata), [False, True])

    def test_text_schematic_keeps_image_and_positioned_labels(self):
        with tempfile.TemporaryDirectory() as directory, pymupdf.open() as document:
            page = document.new_page(width=300, height=200)
            page.insert_text((20, 40), "R101 4.7k C102 100u POWER AMPLIFIER AWH-046")
            page.insert_text((20, 80), "R999", render_mode=3)
            section = {
                "title": "Power Amplifier Assembly (AWH-046)", "pages": {0},
                "text_parts": [(0, page.get_text())],
            }
            output = Path(directory)
            result = convert.write_section(section, 1, output, ["text"], document, "schematic")
            self.assertEqual(len(result[-1]), 1)
            image_path = output / result[-1][0]
            evidence = server._native_designators(image_path)
            self.assertIn("R101", evidence)
            self.assertIn("C102", evidence)
            self.assertNotIn("R999", evidence)
            self.assertTrue(all(0 <= coord <= 1 for coord in evidence["R101"][0]["bbox"]))
            self.assertIn("R999", server._page_text_context(image_path))
            image_path.write_bytes(b"changed image")
            self.assertEqual(server._native_designators(image_path), {})

    def test_legacy_images_work_without_sidecars(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(server._native_designators(Path(directory) / "legacy.png"), {})


class StorageTests(unittest.TestCase):
    def test_entry_points_share_storage_root(self):
        expected = Path("/Users/marshallbenson/Desktop/Desktop - Marshall’s MacBook Air/Benchmark Audio Repair/Schematics")
        self.assertEqual(server.MANUALS_DIR, expected)
        self.assertEqual(server.SCHEMATICS_DIR, expected)
        self.assertEqual(convert.DEFAULT_OUTPUT_DIR, expected)
        workflow_path = Path(__file__).parent / "Extract for Claude.workflow/Contents/document.wflow"
        with workflow_path.open("rb") as stream:
            workflow = plistlib.load(stream)
        command = workflow["actions"][0]["action"]["ActionParameters"]["COMMAND_STRING"]
        self.assertIn('OUTPUT_DIR="{}"'.format(expected), command)
        self.assertNotIn("Claude-Manuals", command)


class PreprocessingTests(unittest.TestCase):
    def test_deskew_low_contrast_scan_without_mutating_original(self):
        image = Image.new("L", (600, 400), 210)
        drawing = ImageDraw.Draw(image)
        for position in range(40, 380, 30):
            drawing.line((50, position, 550, position), fill=160, width=2)
        tilted = image.rotate(2, expand=True, fillcolor=210)
        before = tilted.tobytes()
        self.assertAlmostEqual(estimate_skew(tilted), -2, delta=0.3)
        enhanced = preprocess_image(tilted)
        self.assertLess(abs(estimate_skew(enhanced)), 0.3)
        self.assertGreater(ImageStat.Stat(enhanced).stddev[0], ImageStat.Stat(tilted).stddev[0])
        self.assertEqual(tilted.tobytes(), before)

    def test_blank_and_disabled_preprocessing(self):
        image = Image.new("L", (80, 60), 210)
        self.assertEqual(estimate_skew(image), 0)
        self.assertEqual(preprocess_image(image).size, image.size)
        with patch.dict("os.environ", {"SCHEMATIC_PREPROCESS": "0"}):
            self.assertEqual(preprocess_image(image).tobytes(), image.tobytes())

    def test_scan_classification_despeckle_illumination_and_vertical_skew(self):
        import numpy as np

        # 1. Bitonal scan with isolated 1-2px noise specks + 5x5 solder junction dot
        arr = np.full((240, 240), 255, dtype=np.uint8)
        arr[120:126, 120:126] = 0  # 6x6 junction dot (must be preserved)
        for y in range(10, 200, 12):
            for x in range(10, 200, 18):
                arr[y, x] = 0  # isolated 1px speckle
        self.assertEqual(classify_scan(Image.fromarray(arr)), "bitonal")
        cleaned = despeckle_bitonal(arr)
        self.assertEqual(int(cleaned[10, 10]), 255)
        self.assertEqual(int(cleaned[122, 122]), 0)

        # 2. Uneven spine-shadowed grayscale scan normalized to uniform background
        grad = np.tile(np.linspace(140, 235, 240, dtype=np.uint8), (240, 1))
        grad[100:103, 40:200] = 30
        norm = normalize_illumination(grad)
        self.assertGreater(float(np.mean(norm[:, 10:30])), 230.0)
        self.assertLess(int(norm[101, 100]), 120)

        # 3. Vertical-only schematic lines still detect skew angle accurately
        vert_img = Image.new("L", (400, 600), 220)
        draw = ImageDraw.Draw(vert_img)
        for x in range(40, 360, 30):
            draw.line((x, 40, x, 560), fill=40, width=2)
        tilted = vert_img.rotate(2.5, expand=True, fillcolor=220)
        self.assertAlmostEqual(estimate_skew(tilted), -2.5, delta=0.4)

    def test_rotation_bbox_round_trip_and_png_vision_encoding(self):
        # Place a unique dark marker block on a non-square image and verify coordinate mapping for 0/90/180/270
        w, h = 200, 120
        orig_box = [0.15, 0.25, 0.35, 0.45]
        for deg in (0, 90, 180, 270):
            rot_box = map_bbox_to_rotated(orig_box, deg)
            back = map_bbox_from_rotated(rot_box, deg)
            for a, b in zip(orig_box, back):
                self.assertAlmostEqual(a, b, places=5)
            img = Image.new("L", (w, h), 255)
            ImageDraw.Draw(img).rectangle(
                (int(orig_box[0] * w), int(orig_box[1] * h), int(orig_box[2] * w) - 1, int(orig_box[3] * h) - 1),
                fill=0,
            )
            rotated = rotate_image_cw(img, deg)
            rw, rh = rotated.size
            cx = int(((rot_box[0] + rot_box[2]) / 2) * rw)
            cy = int(((rot_box[1] + rot_box[3]) / 2) * rh)
            self.assertEqual(rotated.getpixel((cx, cy)), 0)

        b64, mime, ew, eh = encode_image_for_vision(Image.new("L", (300, 200), 255), prefer_png=True)
        self.assertEqual(mime, "image/png")
        self.assertEqual((ew, eh), (300, 200))
        self.assertTrue(len(b64) > 0)


class ExtractionAndOcrTests(unittest.TestCase):
    def test_hidden_ocr_pages_classified_as_image_and_oversized_pages_capped(self):
        with pymupdf.open() as doc:
            # Page 1: hidden OCR layer (render_mode=3) like Technics SL-1200MK2
            p1 = doc.new_page(width=612, height=792)
            p1.insert_text((30, 50), "REPLACEMENT PARTS LIST " * 10, render_mode=3)
            # Page 2: malformed giant 5100x6324 pt page like Proton D940
            p2 = doc.new_page(width=5100, height=6324)
            self.assertEqual(convert.classify_pages(doc, set()), ["image", "image"])
            self.assertEqual(convert.sections_from_fonts(doc, set(), ["image", "image"]), [])
            mat = convert._choose_render_matrix(p2, convert.DPI_SCHEMATIC, convert.MAX_SCHEMATIC_PX)
            self.assertLessEqual(max(p2.rect.width * mat.a, p2.rect.height * mat.d), convert.MAX_SCHEMATIC_PX + 1)

    def test_assembly_codes_exclude_model_number_and_support_multiple_brands(self):
        model_tokens = convert._normalize_model_tokens("SL5_SM_TECHNICS")
        self.assertIsNone(convert.extract_assembly_code("DISASSEMBLY INSTRUCTIONS (SL-5)", model_tokens))
        self.assertEqual(convert.extract_assembly_code("Power Amplifier Assembly (AWH-046)"), "AWH-046")
        self.assertEqual(convert.extract_assembly_code("Main Board PCB 19-1361"), "PCB 19-1361")
        self.assertEqual(convert.extract_assembly_code("Power Supply Board (P800)"), "P800")
        self.assertEqual(convert.extract_assembly_code("Driver Board (F-2624)"), "F-2624")

    def test_ocr_two_column_parts_table_and_designator_expansion(self):
        lines = [
            {"text": "Parts List (AWH-046)", "bbox": [0.10, 0.05, 0.80, 0.08], "confidence": 1.0},
            {"text": "Symbol", "bbox": [0.10, 0.12, 0.16, 0.14], "confidence": 1.0},
            {"text": "Description", "bbox": [0.20, 0.12, 0.30, 0.14], "confidence": 1.0},
            {"text": "Part No.", "bbox": [0.38, 0.12, 0.45, 0.14], "confidence": 1.0},
            {"text": "R1", "bbox": [0.10, 0.16, 0.13, 0.18], "confidence": 1.0},
            {"text": "560", "bbox": [0.20, 0.16, 0.25, 0.18], "confidence": 1.0},
            {"text": "RS1P", "bbox": [0.38, 0.16, 0.44, 0.18], "confidence": 1.0},
            {"text": "R2", "bbox": [0.10, 0.20, 0.13, 0.22], "confidence": 1.0},
            {"text": "2.2k", "bbox": [0.20, 0.20, 0.25, 0.22], "confidence": 1.0},
            {"text": "RD1/4", "bbox": [0.38, 0.20, 0.44, 0.22], "confidence": 1.0},
            {"text": "C1", "bbox": [0.56, 0.16, 0.59, 0.18], "confidence": 1.0},
            {"text": "100u", "bbox": [0.66, 0.16, 0.72, 0.18], "confidence": 1.0},
            {"text": "CEA101", "bbox": [0.82, 0.16, 0.90, 0.18], "confidence": 1.0},
            {"text": "C2", "bbox": [0.56, 0.20, 0.59, 0.22], "confidence": 1.0},
            {"text": "47u", "bbox": [0.66, 0.20, 0.72, 0.22], "confidence": 1.0},
            {"text": "CEA470", "bbox": [0.82, 0.20, 0.90, 0.22], "confidence": 1.0},
            {"text": "C3", "bbox": [0.56, 0.24, 0.59, 0.26], "confidence": 1.0},
            {"text": "10u", "bbox": [0.66, 0.24, 0.72, 0.26], "confidence": 1.0},
            {"text": "CEA100", "bbox": [0.82, 0.24, 0.90, 0.26], "confidence": 1.0},
            {"text": "R3", "bbox": [0.10, 0.24, 0.13, 0.26], "confidence": 1.0},
            {"text": "10k", "bbox": [0.20, 0.24, 0.25, 0.26], "confidence": 1.0},
            {"text": "RD103", "bbox": [0.38, 0.24, 0.44, 0.26], "confidence": 1.0},
        ]
        md = ocr_engine.ocr_lines_to_markdown(lines, is_parts_list=True)
        # Left column rows (R1..R3) appear before right column rows (C1..C3)
        self.assertLess(md.index("| R3 |"), md.index("| C1 |"))
        self.assertEqual(
            ocr_engine.extract_designators_from_text("D203~D206 IC201 VR301 R4560K"),
            ["D203", "D204", "D205", "D206", "IC201", "VR301"],
        )
        self.assertEqual(
            ocr_engine.extract_semiconductors("AN6680 2SA798-F STV4H TC001 TC9157AP"),
            ["2SA798-F", "AN6680", "STV4H", "TC9157AP"],
        )


class NewMcpToolsAndValidationTests(ManualFixture):
    def test_search_manual_locate_component_get_parts_list_and_region_crop(self):
        # Populate sidecar with local OCR word and parts table in markdown
        sha = server._source_fingerprints([self.schematic])[self.schematic.name]
        meta = {
            "version": 1, "page": 1, "image_sha256": sha, "orientation": 90,
            "words": [{"text": "Q5", "visible": False, "source": "local-ocr", "confidence": 0.95, "bbox": [0.4, 0.4, 0.5, 0.5]}],
        }
        self.schematic.with_suffix(".text.json").write_text(json.dumps(meta))
        (self.manual / "02-parts-list.md").write_text(
            "# Parts List (AWH-046)\n`parts-list` | **Board:** `AWH-046`\n"
            "![parts]({})\n\n| Designator | Description | Part No. |\n| --- | --- | --- |\n| Q5 | Transistor | 2SD357-C |\n".format(self.parts.name)
        )

        search_out = server.search_manual("manual", "2SD357")
        self.assertIn("2SD357-C", search_out)

        parts_out = server.get_parts_list("manual", "AWH-046")
        self.assertIn("| Q5 |", parts_out)

        loc = server.locate_component("manual", "Q5", "AWH-046")
        self.assertEqual(len(loc), 2)
        self.assertIn("Located `Q5`", loc[0].text)
        self.assertEqual(loc[1].type, "image")

        # get_schematic supports board_id='ALL' and named zoom regions
        zoomed = server.get_schematic("manual", "ALL", page=1, region="top-left", enhance=True)
        self.assertTrue(any(getattr(item, "type", None) == "image" for item in zoomed))

    def test_multiterminal_spice_sanity_checks_and_prompt_caching(self):
        entries, netted = server._parse_spice_lines(
            "X_IC201 VCC GND IN1 OUT1 AN6680\n"
            "VR301 VCC WIPER GND 10k\n"
            "R101 VCC VCC 100\n"
            "Q101 GND GND GND NPN\n"
        )
        self.assertIn("IC201", netted)
        self.assertIn("VR301", netted)
        validated, warnings = server._validate_spice_entries(entries)
        resolved = server._resolved_designators(validated)
        self.assertIn("IC201", resolved)
        self.assertIn("VR301", resolved)
        self.assertNotIn("R101", resolved)
        self.assertNotIn("Q101", resolved)
        self.assertTrue(any("R101" in w for w in warnings))
        self.assertTrue(any("Q101" in w for w in warnings))

        # Verify ephemeral cache_control is attached when 3-tuple image has cache=True
        client = Mock()
        client.messages.create.return_value = SimpleNamespace(
            stop_reason="end_turn", content=[SimpleNamespace(type="text", text="OK")],
        )
        server._vision_call(client, [("AAAA", "image/png", True), ("BBBB", "image/png")], "test")
        sent_content = client.messages.create.call_args.kwargs["messages"][0]["content"]
        self.assertEqual(sent_content[0].get("cache_control"), {"type": "ephemeral"})
        self.assertNotIn("cache_control", sent_content[1])

    def test_board_matching_uses_word_boundaries(self):
        self.assertTrue(server._board_matches_section("P800", Path("01.md"), "# Power Supply (P800)"))
        self.assertFalse(server._board_matches_section("P8", Path("01.md"), "# Power Supply (P800)"))

    def test_analyze_schematic_uses_analysis_model_parts_list_quadrants_and_spread(self):
        # Add a second schematic page (simulating a 2-page foldout spread) + parts list table
        page2 = self.manual / "board-schematic-p002.png"
        Image.new("L", (300, 300), 255).save(page2)
        (self.manual / "01-schematic.md").write_text(
            "# AWH-046\n![p1]({})\n![p2]({})".format(self.schematic.name, page2.name)
        )
        (self.manual / "02-parts-list.md").write_text(
            "# Parts List (AWH-046)\n`parts-list` | **Board:** `AWH-046`\n"
            "![parts]({})\n\n| Designator | Description | Part No. |\n| --- | --- | --- |\n"
            "| D401 | Pitch Lock LED | SVDGL9PR2 |\n| VR302 | 50kB Pitch | EVM503 |\n".format(self.parts.name)
        )

        # Single-page analysis: defaults to ANALYSIS_MODEL, sends overview + 4 quadrant crops, grounds in parts list, warns about 2-page spread
        with patch.object(server, "_vision_call", return_value="Analysis body") as call:
            out = server.analyze_schematic("manual", "AWH-046", page=1)
        self.assertEqual(call.call_args.kwargs["model"], server.ANALYSIS_MODEL)
        self.assertEqual(len(call.call_args.args[1]), 5)  # 1 overview + 4 quadrants
        self.assertIn("PARTS LIST REFERENCE", call.call_args.args[2])
        self.assertIn("Pitch Lock LED", call.call_args.args[2])
        self.assertIn("Parts-list grounded: yes", out)
        self.assertIn("end_page=2", out)

        # Spread analysis with explicit Opus override: analyzes pages 1-2 together (overview + left/right halves each = 6 views)
        with patch.object(server, "_vision_call", return_value="Spread body") as call:
            spread = server.analyze_schematic("manual", "AWH-046", page=1, end_page=2, model="claude-opus-5-5")
        self.assertEqual(call.call_args.kwargs["model"], "claude-opus-5-5")
        self.assertEqual(len(call.call_args.args[1]), 6)
        self.assertIn("Model: claude-opus-5-5", spread)
        self.assertIn("page 1-2", spread)

    def test_default_model_tiers_are_consistent_and_valid(self):
        import typing
        from anthropic.types.model_param import ModelParam

        clean_env = {k: v for k, v in dict(__import__("os").environ).items() if not k.startswith("SCHEMATIC_")}
        with patch.dict("os.environ", clean_env, clear=True):
            reloaded_spec = importlib.util.spec_from_file_location(
                "manual_server_defaults", Path(__file__).parent / "mcp-server" / "main.py",
            )
            reloaded = importlib.util.module_from_spec(reloaded_spec)
            reloaded_spec.loader.exec_module(reloaded)

        self.assertEqual(reloaded.VISION_MODEL, "claude-haiku-5-5")
        self.assertEqual(reloaded.VISION_MODEL, convert.VISION_MODEL)
        self.assertEqual(reloaded.HARD_VISION_MODEL, "claude-sonnet-5-5")
        self.assertEqual(reloaded.ANALYSIS_MODEL, reloaded.HARD_VISION_MODEL)
        self.assertNotEqual(reloaded.ANALYSIS_MODEL, reloaded.VISION_MODEL)

        # Verify defaults are real Anthropic SDK ModelParam literals
        valid_models = set()
        for arg in typing.get_args(ModelParam):
            valid_models.update(typing.get_args(arg))
        for model_id in (reloaded.VISION_MODEL, reloaded.HARD_VISION_MODEL, reloaded.ANALYSIS_MODEL, "claude-opus-5-5"):
            self.assertIn(model_id, valid_models)


class ReextractionHygieneTests(unittest.TestCase):
    def test_prune_moves_only_unproduced_generated_files(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            for name in ("_index.md", "_manifest.json", "01-new.md", "new-schematic-p001.png",
                         "new-schematic-p001.text.json", "06-old-fragment.md", "old-p009.png",
                         "old-p009.text.json", "my-notes.txt"):
                (out / name).write_text("x")
            (out / "_circuits").mkdir()
            (out / "_circuits" / "ALL.json").write_text("{}")
            produced = {"_index.md", "_manifest.json", "01-new.md", "new-schematic-p001.png",
                        "new-schematic-p001.text.json"}
            moved = convert.prune_stale_outputs(out, produced)
            self.assertEqual(moved, ["06-old-fragment.md", "old-p009.png", "old-p009.text.json"])
            self.assertTrue((out / "_superseded" / "06-old-fragment.md").exists())
            self.assertFalse((out / "06-old-fragment.md").exists())
            self.assertTrue((out / "my-notes.txt").exists())
            self.assertTrue((out / "_circuits" / "ALL.json").exists())
            # A later run replaces the previous _superseded contents rather than piling up
            (out / "07-another-old.md").write_text("x")
            self.assertEqual(convert.prune_stale_outputs(out, produced | {"my-notes.txt"}), ["07-another-old.md"])
            self.assertEqual(sorted(f.name for f in (out / "_superseded").iterdir()), ["07-another-old.md"])
            self.assertEqual(convert.prune_stale_outputs(out, produced), [])

    def test_reextracting_a_pdf_clears_old_sections(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf = root / "Small Manual.pdf"
            with pymupdf.open() as document:
                page = document.new_page(width=300, height=200)
                page.insert_text((20, 40), "Power Amplifier Assembly (AWH-046) R101 4.7k")
                document.set_toc([[1, "Power Amplifier Assembly (AWH-046)", 1]])
                document.save(pdf)
            with patch.object(convert, "DEFAULT_OUTPUT_DIR", root / "Schematics"), redirect_stdout(StringIO()):
                convert.convert_pdf(str(pdf))
                output = root / "Schematics" / "small-manual"
                (output / "54-old-adjustment.md").write_text("stale")
                (output / "old-adjustment-p013.png").write_bytes(b"stale")
                convert.convert_pdf(str(pdf))
            self.assertFalse((output / "54-old-adjustment.md").exists())
            self.assertTrue((output / "_superseded" / "old-adjustment-p013.png").exists())
            self.assertTrue((output / "_index.md").exists())
            self.assertTrue(any(output.glob("01-*.md")))


class ListManualsTests(unittest.TestCase):
    def test_groups_current_stale_pending_and_extracted_downloads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            current = root / "technics-sl1200mk2-tt-sm"
            current.mkdir()
            (current / "_index.md").write_text("# idx")
            (current / "_manifest.json").write_text(json.dumps({"stats": {"total": 20, "ocr_backend": "vision"}}))
            (current / "p-p001.text.json").write_text("{}")
            old = root / "pioneer-sx-750"
            old.mkdir()
            (old / "_index.md").write_text("# idx")
            done_dl = root / "Technics SL-1200MK2"
            done_dl.mkdir()
            (done_dl / "Technics-SL1200MK2-tt-sm.pdf").write_bytes(b"%PDF")
            todo_dl = root / "Yamaha CR-2020"
            todo_dl.mkdir()
            (todo_dl / "Yamaha CR-2020 Service Manual.pdf").write_bytes(b"%PDF")
            (root / "_debug").mkdir()
            with patch.object(server, "MANUALS_DIR", root):
                listing = server.list_manuals()
            self.assertIn("Extracted manuals (1)", listing)
            self.assertIn("technics-sl1200mk2-tt-sm (20 pages", listing)
            self.assertIn("pioneer-sx-750", listing.split("Older extractions")[1])
            self.assertIn("re-extract recommended: no _manifest.json", listing)
            self.assertIn("Yamaha CR-2020/", listing.split("not yet extracted")[1])
            self.assertIn("already extracted (1): Technics SL-1200MK2", listing)
            self.assertNotIn("_debug", listing)


class TestPointAndPinoutTests(ManualFixture):
    def _sidecar(self, image, words):
        sha = server._source_fingerprints([image])[image.name]
        meta = {"version": 1, "page": 1, "image_sha256": sha, "orientation": 0, "words": [
            {"text": text, "visible": True, "source": "local-ocr", "confidence": 0.9, "bbox": bbox}
            for text, bbox in words]}
        image.with_suffix(".text.json").write_text(json.dumps(meta))

    def test_locate_component_reports_test_point_values_from_manual_text(self):
        self._sidecar(self.schematic, [("TP28", [0.5, 0.5, 0.55, 0.53])])
        (self.manual / "08-trouble-shooting.md").write_text(
            "# TROUBLE SHOOTING\n*Page 10*\nCheck voltage at TP28 and TP29\n• TP28 - 18.4V\n• TP280 - ignore\n")
        result = server.locate_component("manual", "TP28")
        self.assertIn("## Manual Text References", result[0].text)
        self.assertIn("TP28 - 18.4V", result[0].text)
        self.assertNotIn("TP280", result[0].text)
        self.assertEqual(result[1].type, "image")
        # A designator with no sidecar hit still reports its text mentions
        missing = server.locate_component("manual", "TP29")
        self.assertIn("Manual text mentioning TP29", missing[0].text)

    def test_ic_pinout_maps_designator_to_part_number_and_returns_both_views(self):
        table = self.manual / "voltage-adjustment-p013.png"
        Image.new("L", (300, 300), 255).save(table)
        self._sidecar(self.schematic, [("IC201", [0.3, 0.3, 0.36, 0.33])])
        self._sidecar(table, [("AN6680", [0.6, 0.2, 0.7, 0.23])])
        (self.manual / "02-parts-list.md").write_text(
            "# Parts List\n| Designator | Description | Part No. |\n| --- | --- | --- |\n"
            "| IC201 | AN6680 | Integrated Circuit |\n")
        (self.manual / "11-adjustment.md").write_text("# ADJUSTMENT\nIC201 (AN6680) pin 9 VCC 10.2V\n")
        by_designator = server.ic_pinout("manual", "IC201")
        self.assertIn("Part number(s) from parts list: AN6680", by_designator[0].text)
        self.assertIn("pin 9 VCC 10.2V", by_designator[0].text)
        self.assertEqual([item.type for item in by_designator[1:]], ["image", "image"])
        by_part = server.ic_pinout("manual", "AN6680")
        self.assertIn("Designator(s) from parts list: IC201", by_part[0].text)
        self.assertEqual(len(by_part), 3)


class ModelTierUsageTests(ManualFixture):
    def test_netlist_pass_one_uses_analysis_model_and_prompt_requests_test_points(self):
        with patch.object(server, "_vision_call", return_value="R101 VCC GND 100") as call:
            server.generate_netlist("manual", "AWH-046", save_json=False)
        pass_one = [c for c in call.call_args_list if c.args[2].startswith("You are an expert")]
        self.assertTrue(pass_one)
        self.assertTrue(all(c.kwargs.get("model") == "test-analysis-model" for c in pass_one))
        with patch.object(server, "_vision_call", return_value="Analysis body") as call:
            server.analyze_schematic("manual", "AWH-046", page=1)
        self.assertIn("**Test Points**", call.call_args.args[2])


class BoardPhotoImagingTests(unittest.TestCase):
    def test_load_board_photo_preserves_rgb_and_applies_exif_orientation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "board_top.jpg"
            img = Image.new("RGB", (200, 100), (20, 120, 40))
            exif = img.getexif()
            exif[274] = 6  # Orientation=6 -> rotate 90 deg CW -> size becomes (100, 200)
            img.save(path, format="JPEG", exif=exif)

            loaded = load_board_photo(path)
            self.assertEqual(loaded.mode, "RGB")
            self.assertEqual(loaded.size, (100, 200))

            with self.assertRaises(FileNotFoundError):
                load_board_photo(Path(directory) / "does-not-exist.jpg")

    def test_align_bottom_photo_mirrors_rotates_and_enhances_without_mutation(self):
        src = Image.new("RGB", (120, 80), (15, 90, 35))
        # Put a bright red marker in the top-left corner
        ImageDraw.Draw(src).rectangle((0, 0, 15, 15), fill=(240, 20, 20))
        before = src.tobytes()

        horiz = align_bottom_photo(src, flip_axis="horizontal", rotation_cw=0, enhance_copper=False)
        self.assertEqual(src.tobytes(), before)
        self.assertGreater(horiz.getpixel((112, 8))[0], 200)  # moved to top-right
        self.assertLess(horiz.getpixel((8, 8))[0], 60)

        vert = align_bottom_photo(src, flip_axis="vertical", rotation_cw=0, enhance_copper=False)
        self.assertGreater(vert.getpixel((8, 72))[0], 200)  # moved to bottom-left

        enh = align_bottom_photo(src, flip_axis="horizontal", rotation_cw=90, enhance_copper=True)
        self.assertEqual(enh.size, (80, 120))
        self.assertEqual(enh.mode, "RGB")

        self.assertEqual(normalize_flip_axis("LR"), "horizontal")
        self.assertEqual(normalize_flip_axis("top-bottom"), "vertical")
        with self.assertRaises(ValueError):
            normalize_flip_axis("diagonal")

    def test_coordinate_grid_quadrants_and_alignment_comparison(self):
        top = Image.new("RGB", (400, 300), (25, 110, 45))
        bottom = Image.new("RGB", (800, 600), (20, 95, 40))

        gridded = add_coordinate_grid(top, cols=4, rows=4, header="TOP")
        self.assertEqual(gridded.mode, "RGB")
        self.assertGreater(gridded.width, top.width)
        self.assertGreater(gridded.height, top.height)

        quads = crop_aligned_quadrants(top, bottom, grid=(2, 2), overlap=0.14)
        self.assertEqual([q["label"] for q in quads], ["top-left", "top-right", "bottom-left", "bottom-right"])
        self.assertIn("A1", quads[0]["cells"])
        self.assertIn("D4", quads[-1]["cells"])
        # Bottom crop is 2x top crop dimensions because bottom photo is 2x resolution
        self.assertAlmostEqual(quads[0]["bottom"].width / quads[0]["top"].width, 2.0, delta=0.05)

        comp = create_alignment_comparison(top, bottom, flip_note="horizontal")
        self.assertGreater(comp.width, top.width)
        b64, mime, ew, eh = encode_board_photo_for_vision(top, max_px=300)
        self.assertEqual(mime, "image/jpeg")
        self.assertEqual(ew, 300)
        self.assertTrue(len(b64) > 0)


class SchematicRendererTests(unittest.TestCase):
    def test_render_svg_and_rasterize_png_with_mixed_components_and_uncertainties(self):
        import xml.etree.ElementTree as ET

        circuit = {
            "id": "amp_pre",
            "name": "Preamp & Filter <Rev A>",
            "components": [
                {"designator": "R1", "type": "resistor", "value": "4.7k", "functionalBlock": "input",
                 "boardPosition": [0.1, 0.2], "pins": [{"id": "1", "netID": "SIG_IN"}, {"id": "2", "netID": "n1"}]},
                {"designator": "C1", "type": "capacitor_electrolytic", "value": "47uF 35V", "functionalBlock": "input",
                 "boardPosition": [0.3, 0.2], "pins": [{"id": "+", "netID": "n1"}, {"id": "-", "netID": "GND"}]},
                {"designator": "Q1", "type": "transistor_npn", "value": "2SC1815", "functionalBlock": "gain",
                 "boardPosition": [0.5, 0.4], "pins": [{"id": "C", "netID": "+15V"}, {"id": "B", "netID": "n1"}, {"id": "E", "netID": "n2"}]},
                {"designator": "VR1", "type": "potentiometer", "value": "10k", "functionalBlock": "gain",
                 "boardPosition": [0.7, 0.4], "pins": [{"id": "1", "netID": "n2"}, {"id": "W", "netID": "OUT"}, {"id": "3", "netID": "-15V"}]},
                {"designator": "IC1", "type": "ic", "value": "NE5532", "functionalBlock": "gain",
                 "boardPosition": [0.6, 0.7], "pins": [
                     {"id": "1", "netID": "OUT"}, {"id": "2", "netID": "n2"},
                     {"id": "3", "netID": "SIG_IN"}, {"id": "4", "netID": "-15V"},
                     {"id": "5", "netID": "GND"}, {"id": "6", "netID": "n3"},
                     {"id": "7", "netID": "n3"}, {"id": "8", "netID": "+15V"},
                 ]},
                {"designator": "D1", "type": "led", "value": "RED", "functionalBlock": "input",
                 "boardPosition": [0.2, 0.8], "pins": [{"id": "A", "netID": "+15V"}, {"id": "K", "netID": "GND"}]},
                {"designator": "J1", "type": "connector", "value": "3P HDR", "functionalBlock": "input",
                 "boardPosition": [0.05, 0.5], "pins": [{"id": "1", "netID": "+15V"}, {"id": "2", "netID": "GND"}, {"id": "3", "netID": "-15V"}]},
            ],
            "functionalBlocks": [
                {"id": "input", "name": "Input & Power", "color": "blue", "componentIDs": ["J1", "R1", "C1", "D1"]},
                {"id": "gain", "name": "Gain Stage", "color": "green", "componentIDs": ["Q1", "VR1", "IC1"]},
            ],
            "nets": [{"id": "GND", "connectedPins": []}, {"id": "+15V", "connectedPins": []}, {"id": "n1", "connectedPins": []}],
        }
        unresolved = [{"raw": "R9 n9? GND 1k?", "designator": "R9", "nodes": ["n9?", "GND"], "value": "1k?"}]

        svg = render_schematic_svg(circuit, unresolved_entries=unresolved)
        root = ET.fromstring(svg)  # must be valid XML
        self.assertTrue(root.tag.endswith("svg"))
        for token in ("Preamp &amp; Filter &lt;Rev A&gt;", "R1", "C1", "Q1", "VR1", "IC1", "D1", "J1", "R9", "+15V", "-15V", "GND", "n9?", "#D97706"):
            self.assertIn(token, svg)

        png_img = rasterize_schematic_svg(svg, dpi=120, max_px=1400)
        self.assertEqual(png_img.mode, "RGB")
        self.assertLessEqual(max(png_img.size), 1401)
        self.assertGreater(ImageStat.Stat(png_img).stddev[0], 5.0)


class BoardPhotoSchematicReconstructionTests(ManualFixture):
    def _make_photo(self, folder: Path, name: str, color: tuple[int, int, int] = (30, 110, 45)) -> Path:
        p = folder / name
        img = Image.new("RGB", (320, 240), color)
        ImageDraw.Draw(img).rectangle((20, 20, 300, 220), outline=(220, 220, 220), width=3)
        img.save(p, format="JPEG")
        return p

    def test_full_three_pass_both_sides_multi_angle_reconstruction(self):
        photos = self.root / "photos"
        photos.mkdir()
        top_ov = self._make_photo(photos, "top_overhead.jpg", (30, 120, 50))
        top_ang = self._make_photo(photos, "top_oblique.jpg", (35, 115, 55))
        bot_ov = self._make_photo(photos, "bottom_overhead.jpg", (20, 90, 40))
        bot_rk = self._make_photo(photos, "bottom_raking.jpg", (25, 95, 45))

        pass1_resp = "```json\n" + json.dumps({
            "board_summary": {
                "board_type": "Single-sided through-hole PCB",
                "layer_estimate": "single-sided",
                "multi_layer_warning": "",
                "circuit_function_hypothesis": "Single-transistor buffer preamp",
                "silkscreen_present": True,
                "damage_or_rework_notes": [],
            },
            "alignment": {
                "recommended_flip_axis": "horizontal",
                "bottom_rotation_cw": 0,
                "landmarks": ["J1 header top-left matches raw bottom top-right"],
                "photo_roles": [
                    {"photo": "top_overhead.jpg", "side": "top", "angle": "overhead", "useful_for": "layout"},
                    {"photo": "top_oblique.jpg", "side": "top", "angle": "oblique", "useful_for": "cap sides"},
                ],
            },
            "components": [
                {"designator": "R1", "silkscreen_printed": True, "type": "resistor", "value": "4.7k",
                 "markings_observed": "yellow-violet-red-gold", "source_photos": ["top_overhead.jpg"],
                 "package": "axial 1/4W", "side": "top", "position": [0.2, 0.25], "grid_cell": "A1",
                 "pins": ["1", "2"], "pinout_note": "", "confidence": "high", "uncertainties": []},
                {"designator": "R2", "silkscreen_printed": True, "type": "resistor", "value": "10k?",
                 "markings_observed": "brown-black-orange? glare", "source_photos": ["top_overhead.jpg"],
                 "package": "axial 1/4W", "side": "top", "position": [0.75, 0.75], "grid_cell": "D4",
                 "pins": ["1", "2"], "pinout_note": "", "confidence": "low", "uncertainties": ["glare on band 3"]},
                {"designator": "Q1", "silkscreen_printed": True, "type": "transistor_npn", "value": "2SC1815",
                 "markings_observed": "C1815 GR from top_oblique.jpg", "source_photos": ["top_oblique.jpg"],
                 "package": "TO-92", "side": "top", "position": [0.5, 0.45], "grid_cell": "B2",
                 "pins": ["B", "C", "E"], "pinout_note": "ECB facing flat", "confidence": "high", "uncertainties": []},
            ],
            "power_rails_and_connectors": ["VCC rail along top edge, GND pour at bottom"],
            "functional_blocks": [
                {"id": "buffer", "name": "Buffer Stage", "description": "Common-emitter buffer",
                 "color": "green", "componentIDs": ["R1", "R2", "Q1"]},
            ],
        }) + "\n```"

        pass2_resp = (
            "```spice\n"
            "* SPICE Netlist: Buffer Board\n"
            "R1 VCC n1 4.7k\n"
            "R2 n1? GND 10k?\n"
            "Q1 VCC n1 n2 NPN\n"
            ".END\n"
            "```\n"
            "```json\n"
            '{"trace_notes": ["GND pour along row 4"], "unresolved_regions": ["D4"], '
            '"continuity_checks": [{"from": "R2 pin 1", "to": "Q1 base", "reason": "Glare at D4"}], '
            '"component_updates": []}\n'
            "```"
        )

        pass3_resp = (
            "```spice\n"
            "R2 n1 GND 10k\n"
            "```\n"
            "```json\n"
            '{"component_updates": [{"designator": "R2", "value": "10k", "markings_observed": "brown-black-orange-gold confirmed on crop"}], '
            '"continuity_checks": []}\n'
            "```"
        )

        with patch.object(server, "_vision_call", side_effect=[pass1_resp, pass2_resp, pass3_resp]) as call, \
                patch.object(server, "_local_silkscreen_ocr_hints", return_value=(["R1", "R2", "Q1"], ["2SC1815"])):
            result = server.construct_schematic_from_photos(
                board_name="Buffer Board",
                top_photos=[str(top_ov), str(top_ang)],
                bottom_photos=[str(bot_ov), str(bot_rk)],
            )

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].type, "text")
        self.assertEqual(result[1].type, "image")
        report = result[0].text
        self.assertIn("100% coverage", report)
        self.assertIn("R2 n1 GND 10k", report)
        self.assertIn("Buffer Stage", report)

        # Pass 1, Pass 2, and 1 targeted Pass 3 quadrant call (bottom-right D4 only!)
        self.assertEqual(call.call_count, 3)
        # Pass 3 attached ephemeral caching to the side-by-side overview + 3 quadrant views
        p3_images = call.call_args_list[2].args[1]
        self.assertTrue(len(p3_images[0]) == 3 and p3_images[0][2] is True)
        self.assertEqual(len(p3_images), 4)

        # Verify persisted artifacts under _reconstructed/buffer-board/
        out_dir = self.root / "_reconstructed" / "buffer-board"
        self.assertTrue((out_dir / "_circuits" / "BUFFER-BOARD.json").exists())
        self.assertTrue((out_dir / "buffer-board-netlist.cir").exists())
        self.assertTrue((out_dir / "buffer-board-schematic.svg").exists())
        self.assertTrue((out_dir / "buffer-board-schematic.png").exists())
        self.assertTrue((out_dir / "buffer-board-alignment.png").exists())
        self.assertTrue((out_dir / "buffer-board-report.md").exists())

        saved = json.loads((out_dir / "_circuits" / "BUFFER-BOARD.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["photoReconstruction"]["flipAxis"], "horizontal")
        self.assertEqual(len(saved["photoReconstruction"]["photos"]), 4)
        q1 = next(c for c in saved["components"] if c["designator"] == "Q1")
        self.assertEqual({p["id"]: p["netID"] for p in q1["pins"]}, {"C": "VCC", "B": "n1", "E": "n2"})
        r2 = next(c for c in saved["components"] if c["designator"] == "R2")
        self.assertEqual(r2["value"], "10k")
        # _reconstructed folder must not pollute list_manuals
        self.assertNotIn("_reconstructed", server.list_manuals())

    def test_photo_dir_auto_classifies_unrenamed_camera_roll_photos(self):
        roll = self.root / "iphone_roll"
        roll.mkdir()
        self._make_photo(roll, "IMG_4021.jpg", (40, 120, 40))
        self._make_photo(roll, "IMG_4022.jpg", (20, 90, 30))

        pass1_resp = "```json\n" + json.dumps({
            "board_summary": {"layer_estimate": "single-sided", "silkscreen_present": False},
            "alignment": {
                "recommended_flip_axis": "vertical",
                "bottom_rotation_cw": 180,
                "photo_roles": [
                    {"photo": "IMG_4021.jpg", "side": "top", "angle": "overhead"},
                    {"photo": "IMG_4022.jpg", "side": "bottom", "angle": "overhead"},
                ],
            },
            "components": [
                {"designator": "R1", "silkscreen_printed": False, "type": "resistor", "value": "1k",
                 "position": [0.5, 0.5], "grid_cell": "B2", "pins": ["1", "2"]},
            ],
            "functional_blocks": [],
        }) + "\n```"
        pass2_resp = "```spice\nR1 VCC GND 1k\n.END\n```"

        with patch.object(server, "_vision_call", side_effect=[pass1_resp, pass2_resp]) as call, \
                patch.object(server, "_local_silkscreen_ocr_hints", return_value=([], [])):
            result = server.construct_schematic_from_photos(
                board_name="Mystery PCB",
                photo_dir=str(roll),
                detail_crops=False,
                save_output=False,
            )

        self.assertEqual(call.call_count, 2)
        report = result[0].text
        self.assertIn("Auto-classified additional photos from Pass 1: 1 top, 1 bottom", report)
        self.assertIn("vertical + 180° CW", report)
        self.assertNotIn("No bottom (solder-side) photos", report)
        # Pass 2 received gridded top + gridded aligned bottom + raw aligned bottom = 3 images
        self.assertEqual(len(call.call_args_list[1].args[1]), 3)

    def test_uncertain_traces_shorted_passives_multilayer_and_manual_save(self):
        photos = self.root / "single_side"
        photos.mkdir()
        top_only = self._make_photo(photos, "top_main.jpg")

        pass1_resp = "```json\n" + json.dumps({
            "board_summary": {"layer_estimate": "multi-layer-suspected", "silkscreen_present": True},
            "alignment": {"recommended_flip_axis": "horizontal", "bottom_rotation_cw": 0},
            "components": [
                {"designator": "R1", "type": "resistor", "value": "100", "position": [0.2, 0.2], "pins": ["1", "2"]},
                {"designator": "R2", "type": "resistor", "value": "4.7k?", "position": [0.6, 0.6], "pins": ["1", "2"]},
            ],
            "functional_blocks": [],
        }) + "\n```"
        # R1 has impossible self-short; R2 has uncertain net
        pass2_resp = "```spice\nR1 VCC VCC 100\nR2 n5? GND 4.7k?\n.END\n```"

        with patch.object(server, "_vision_call", side_effect=[pass1_resp, pass2_resp]), \
                patch.object(server, "_local_silkscreen_ocr_hints", return_value=([], [])):
            result = server.construct_schematic_from_photos(
                board_name="AWH-099",
                top_photos=[str(top_only)],
                manual_name="manual",
                detail_crops=False,
                render_schematic=False,
            )

        self.assertEqual(len(result), 1)
        report = result[0].text
        self.assertIn("Only top (component-side) photos were provided", report)
        self.assertIn("MULTI-LAYER WARNING", report)
        self.assertIn("impossible short", report)
        self.assertIn("* UNRESOLVED:", report)
        self.assertIn("DMM Continuity & Verification Checklist", report)

        # Saved into existing manual's _circuits/ with zero unverified nets
        saved = server._load_circuit_json(self.manual, "AWH-099")
        self.assertIsNotNone(saved)
        self.assertEqual(saved["nets"], [])
        self.assertEqual(len(saved["photoReconstruction"]["unresolvedEntries"]), 2)

    def test_input_validation_errors(self):
        self.assertIn("board_name cannot be empty", server.construct_schematic_from_photos("")[0].text)
        self.assertIn("Invalid flip_axis", server.construct_schematic_from_photos("B1", flip_axis="diagonal")[0].text)
        self.assertIn("No board photos provided", server.construct_schematic_from_photos("B1")[0].text)
        self.assertIn("Photo not found", server.construct_schematic_from_photos("B1", top_photos=["/nope/img.jpg"])[0].text)
        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": ""}):
            self.assertIn("ANTHROPIC_API_KEY not set", server.construct_schematic_from_photos("B1", top_photos=["/x.jpg"])[0].text)

    def test_numbered_filenames_pin_ranges_spice_spacing_and_bulk_update_rejection(self):
        # Numbered top1/bottom1 filenames classify cleanly
        folder = self.root / "numbered"
        folder.mkdir()
        for name in ("top1_overhead.jpg", "top2_angled.jpg", "bottom1_dec17.jpg", "bottom2_latest.jpg"):
            self._make_photo(folder, name)
        top, bot, extra, _, errs = server._resolve_board_photos(None, None, None, str(folder))
        self.assertEqual(errs, [])
        self.assertEqual([p.name for p in top], ["top1_overhead.jpg", "top2_angled.jpg"])
        self.assertEqual([p.name for p in bot], ["bottom1_dec17.jpg", "bottom2_latest.jpg"])
        self.assertEqual(extra, [])

        # Pin range "1-16" expands into 16 pins; prose "edge pins" ignored
        pins16 = server._default_pins_for_type("ic", ["1-16"])
        self.assertEqual([p["id"] for p in pins16], [str(i) for i in range(1, 17)])
        pins_mod = server._default_pins_for_type("module", ["edge pins"])
        self.assertEqual(len(pins_mod), 2)

        # Space before trailing '?' normalizes cleanly so SW1 doesn't invent a 3rd pin
        entries, _ = server._parse_spice_lines("SW1 n1? n2? SPST ?")
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["nodes"], ["n1?", "n2?"])
        self.assertEqual(entries[0]["value"], "SPST?")

        # Range summary designators like "R1-R16" are rejected by _apply_component_updates
        inv = {"components": [{"designator": "R1", "value": "?"}]}
        server._apply_component_updates(inv, [
            {"designator": "R1-R16", "value": "UNK", "markings_observed": "bands unclear"},
            {"designator": "R1", "value": "220k"},
        ])
        self.assertEqual([c["designator"] for c in inv["components"]], ["R1"])
        self.assertEqual(inv["components"][0]["value"], "220k")

        # Isolated single-pin stub nets (e.g. R5 n_r5a n_r5b 33k) are demoted to uncertain,
        # while truly joined nets (R1/R2 sharing n1) and rail-connected pins remain resolved.
        parsed, _ = server._parse_spice_lines(
            "R1 VCC n1 4.7k\nR2 n1 GND 10k\nR5 n_r5a n_r5b 33k\n"
        )
        demoted, warns = server._demote_isolated_stub_nets(parsed)
        resolved = server._resolved_designators(demoted)
        self.assertEqual(resolved, {"R1", "R2"})
        self.assertTrue(any("R5" in w for w in warns))


class MouserApiTests(unittest.TestCase):
    def _sample_part(
        self,
        mouser_pn="512-KSC1815YTA",
        mpn="KSC1815YTA",
        mfr="onsemi",
        desc="Bipolar Transistors - BJT NPN 50V 150mA TO-92",
        stock="15420",
        min_q="1",
        mult_q="1",
        lifecycle="Active",
        price_breaks=None,
    ):
        return {
            "MouserPartNumber": mouser_pn,
            "ManufacturerPartNumber": mpn,
            "Manufacturer": mfr,
            "Description": desc,
            "AvailabilityInStock": stock,
            "Availability": "{} In Stock".format(stock) if int(stock) > 0 else "None",
            "Min": min_q,
            "Mult": mult_q,
            "LifecycleStatus": lifecycle,
            "ROHSStatus": "RoHS Compliant",
            "ProductDetailUrl": "https://www.mouser.com/ProductDetail/{}".format(mouser_pn),
            "DataSheetUrl": "https://www.mouser.com/datasheet/{}.pdf".format(mpn),
            "PriceBreaks": price_breaks if price_breaks is not None else [
                {"Quantity": 1, "Price": "$0.25", "Currency": "USD"},
                {"Quantity": 10, "Price": "$0.14", "Currency": "USD"},
            ],
        }

    def test_helpers_pricing_moq_ranking_sanitization_and_csv_roundtrip(self):
        self.assertTrue(mouser_client.looks_like_part_number("KSC1815YTA"))
        self.assertTrue(mouser_client.looks_like_part_number("512-KSC1815YTA|595-RC4558P"))
        self.assertFalse(mouser_client.looks_like_part_number("Nichicon UPW 470uF 35V"))
        self.assertFalse(mouser_client.looks_like_part_number("resistor"))

        self.assertAlmostEqual(mouser_client.parse_price("$1,234.50"), 1234.50)
        self.assertEqual(mouser_client.parse_int("15,420 In Stock"), 15420)

        # Price-break tip fires when 10 @ $0.14 = $1.40 beats 6 @ $0.25 = $1.50
        unit, curr, tip = mouser_client.unit_price_for_qty(
            [{"Quantity": 1, "Price": "$0.25", "Currency": "USD"},
             {"Quantity": 10, "Price": "$0.14", "Currency": "USD"}],
            qty=6,
        )
        self.assertAlmostEqual(unit, 0.25)
        self.assertEqual(curr, "USD")
        self.assertIn("qty 10", tip)

        # MOQ / Mult adjustment
        oq, notes = mouser_client.adjust_qty_for_moq(qty=4, min_qty=5, mult_qty=5)
        self.assertEqual(oq, 5)
        self.assertTrue(any("MOQ" in n for n in notes))

        # pick_best_part prefers Cut Tape (Min=1) over Full Reel (Min=2000)
        cut_tape = mouser_client.normalize_part(self._sample_part(mouser_pn="512-KSC1815YTA", min_q="1", stock="5000"), qty=4)
        full_reel = mouser_client.normalize_part(self._sample_part(mouser_pn="512-KSC1815YTA-TR", min_q="2000", stock="50000"), qty=4)
        best = mouser_client.pick_best_part([full_reel, cut_tape], query="KSC1815YTA", qty=4)
        self.assertEqual(best["mouser_part_number"], "512-KSC1815YTA")

        # API key redaction in error strings
        self.assertNotIn("secret-123", mouser_client.sanitize_mouser_error(
            "POST https://api.mouser.com/api/v1/cart?apiKey=secret-123&cartKey=abc failed"
        ))
        self.assertIn("apiKey=REDACTED", mouser_client.sanitize_mouser_error(
            "url?apiKey=secret-123&x=1"
        ))

        # BOM CSV round-trip
        csv_text = mouser_client.build_mouser_bom_csv([
            {"customer_part_number": "SE-A5 Q401", "requested_qty": 4, "part": cut_tape},
        ])
        with tempfile.TemporaryDirectory() as directory:
            csv_file = Path(directory) / "bom.csv"
            csv_file.write_text(csv_text, encoding="utf-8")
            parsed = mouser_client.parse_bom_csv(csv_file)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["part_number"], "512-KSC1815YTA")
        self.assertEqual(parsed[0]["customer_part_number"], "SE-A5 Q401")
        self.assertEqual(parsed[0]["quantity"], 4)

    def test_mouser_search_and_missing_key_guidance(self):
        with patch.dict("os.environ", {"MOUSER_API_KEY": "", "MOUSER_SEARCH_API_KEY": ""}):
            msg = server.mouser_search("KSC1815YTA")
        self.assertIn("claude_desktop_config.json", msg)
        self.assertIn("MOUSER_API_KEY", msg)

        mock_resp = SimpleNamespace(
            status_code=200,
            json=lambda: {"Errors": [], "SearchResults": {"NumberOfResults": 1, "Parts": [self._sample_part()]}},
            text="",
        )
        with patch.dict("os.environ", {"MOUSER_API_KEY": "test-mouser-key"}), \
                patch.object(mouser_client.httpx, "Client") as client_cls:
            client_cls.return_value.__enter__.return_value.post.return_value = mock_resp
            out = server.mouser_search("KSC1815YTA", quantity=6)
        self.assertIn("512-KSC1815YTA", out)
        self.assertIn("15,420", out)
        self.assertIn("Price break:", out)
        # Verify SearchByPartRequest payload used part-number endpoint
        call_args = client_cls.return_value.__enter__.return_value.post.call_args
        self.assertIn("/search/partnumber", call_args.args[0])
        self.assertEqual(call_args.kwargs["json"]["SearchByPartRequest"]["mouserPartNumber"], "KSC1815YTA")

    def test_mouser_order_quote_save_csv_and_cart_flows(self):
        p_q401 = self._sample_part(mouser_pn="512-KSC1815YTA", mpn="KSC1815YTA", stock="4000")
        p_cap = self._sample_part(
            mouser_pn="647-UPW1V471MPD", mpn="UPW1V471MPD", mfr="Nichicon",
            desc="Aluminum Electrolytic Capacitors 470uF 35V 105C", stock="2500",
            price_breaks=[{"Quantity": 1, "Price": "$0.82", "Currency": "USD"}],
        )
        p_oos = self._sample_part(
            mouser_pn="595-AN6552", mpn="AN6552", mfr="Panasonic",
            desc="Obsolete Op Amp", stock="0", lifecycle="Obsolete", price_breaks=[],
        )

        def fake_post(url, params=None, json=None, headers=None):
            if "/search/partnumber" in url:
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {"Errors": [], "SearchResults": {"NumberOfResults": 2, "Parts": [p_q401, p_oos]}},
                    text="",
                )
            if "/search/keyword" in url:
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {"Errors": [], "SearchResults": {"NumberOfResults": 1, "Parts": [p_cap]}},
                    text="",
                )
            if "/cart/items/insert" in url:
                self.assertEqual(params["apiKey"], "order-key")
                self.assertEqual(len(json["CartItems"]), 3)
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {
                        "CartKey": "11111111-2222-3333-4444-555555555555",
                        "CartItems": json["CartItems"],
                        "MerchandiseTotal": 2.64,
                        "CurrencyCode": "USD",
                        "Errors": [],
                    },
                    text="",
                )
            raise AssertionError("Unexpected POST URL: {}".format(url))

        def fake_get(url, params=None, headers=None):
            self.assertIn("/cart", url)
            self.assertEqual(params["cartKey"], "11111111-2222-3333-4444-555555555555")
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "CartKey": params["cartKey"],
                    "CartItems": [{"MouserPartNumber": "512-KSC1815YTA", "MfrPartNumber": "KSC1815YTA",
                                   "CustomerPartNumber": "SE-A5 Q401", "Quantity": 4, "UnitPrice": "$0.25", "ExtendedPrice": "$1.00"}],
                    "MerchandiseTotal": 1.00,
                    "CurrencyCode": "USD",
                    "Errors": [],
                },
                text="",
            )

        with tempfile.TemporaryDirectory() as directory:
            csv_out = Path(directory) / "job205_bom.csv"
            env = {"MOUSER_SEARCH_API_KEY": "search-key", "MOUSER_ORDER_API_KEY": "order-key"}
            with patch.dict("os.environ", env), patch.object(mouser_client.httpx, "Client") as client_cls:
                inst = client_cls.return_value.__enter__.return_value
                inst.post.side_effect = fake_post
                inst.get.side_effect = fake_get

                report = server.mouser_order(
                    items=[
                        {"part_number": "KSC1815YTA", "quantity": 4, "customer_part_number": "SE-A5 Q401"},
                        {"keyword": "Nichicon UPW 470uF 35V", "quantity": 2, "designator": "C401 C402", "manufacturer": "Nichicon"},
                        {"part_number": "AN6552", "quantity": 1, "designator": "IC301"},
                    ],
                    action="cart",
                    job_name="Job 205 SE-A5",
                    output_path=str(csv_out),
                )
                cart_view = server.mouser_order(action="get_cart", cart_key="11111111-2222-3333-4444-555555555555")

            self.assertIn("512-KSC1815YTA", report)
            self.assertIn("647-UPW1V471MPD", report)
            self.assertIn("$2.64", report)
            self.assertIn("Lifecycle: Obsolete", report)
            self.assertIn("11111111-2222-3333-4444-555555555555", report)
            self.assertTrue(csv_out.exists())
            csv_content = csv_out.read_text(encoding="utf-8")
            self.assertIn("Mouser Part Number,Manufacturer Part Number,Manufacturer,Customer Part Number,Description,Quantity", csv_content)
            self.assertIn("512-KSC1815YTA,KSC1815YTA,onsemi,SE-A5 Q401", csv_content)

            self.assertIn("# Mouser Cart:", cart_view)
            self.assertIn("512-KSC1815YTA", cart_view)

            # Re-quoting directly from the saved BOM CSV also works
            with patch.dict("os.environ", env), patch.object(mouser_client.httpx, "Client") as client_cls:
                client_cls.return_value.__enter__.return_value.post.side_effect = fake_post
                re_quote = server.mouser_order(bom_csv_path=str(csv_out), action="quote")
            self.assertIn("512-KSC1815YTA", re_quote)

    def test_cart_auth_failure_still_returns_verified_quote_and_csv(self):
        part = self._sample_part()

        def fake_post(url, params=None, json=None, headers=None):
            if "/search/partnumber" in url:
                return SimpleNamespace(status_code=200, json=lambda: {"Errors": [], "SearchResults": {"Parts": [part]}}, text="")
            return SimpleNamespace(status_code=401, json=lambda: {}, text="Unauthorized")

        with patch.dict("os.environ", {"MOUSER_API_KEY": "search-only-key", "MOUSER_ORDER_API_KEY": "", "MOUSER_CART_API_KEY": ""}), \
                patch.object(mouser_client.httpx, "Client") as client_cls:
            client_cls.return_value.__enter__.return_value.post.side_effect = fake_post
            out = server.mouser_order(items=[{"part_number": "KSC1815YTA", "quantity": 2}], action="cart")
        self.assertIn("Mouser Cart (API Call Not Completed)", out)
        self.assertIn("MOUSER_ORDER_API_KEY", out)
        self.assertIn("512-KSC1815YTA", out)
        self.assertIn("## Mouser BOM Tool CSV", out)

    def test_mcp_tools_and_mouser_order_prompt_registered(self):
        tool_names = {t.name for t in server.mcp._tool_manager.list_tools()}
        self.assertIn("mouser_search", tool_names)
        self.assertIn("mouser_order", tool_names)
        prompt_names = {p.name for p in server.mcp._prompt_manager.list_prompts()}
        self.assertIn("mouser-order", prompt_names)
        prompt_text = server.mouser_order_prompt("Job 205 Pioneer SX-750 caps")
        self.assertIn("mouser_search", prompt_text)
        self.assertIn("mouser_order", prompt_text)


if __name__ == "__main__":
    unittest.main()