"""Tests for Zap codec (pack, unpack, check, cmp), token guard, and adversarial inputs."""

from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zap import check, cmp, pack, unpack


class TestZapCodec(unittest.TestCase):
    def test_empty_and_tiny_passthrough_token_guard(self) -> None:
        for sample in ["", "hi", "Fix the bug in app.py", "Return exact JSON."]:
            res_auto = pack(sample, mode="auto")
            self.assertTrue(res_auto.sem_ok)
            self.assertLessEqual(res_auto.out_tok, res_auto.src_tok)
            for mode in ("exact", "ail", "uni"):
                res = pack(sample, mode=mode)
                self.assertTrue(res.byte_ok)
                self.assertTrue(res.sem_ok)
                self.assertLessEqual(res.out_tok, res.src_tok)
                self.assertEqual(unpack(res.out).out, sample)

    def test_json_pretty_print_lossless_and_savings(self) -> None:
        obj = {
            "service": "payment-gateway-production",
            "environment": "production",
            "endpoints": [
                {
                    "url": f"https://api.payments.internal.company.com/v2/transactions/{op}",
                    "timeout_ms": 5000,
                    "retry_policy": "exponential_backoff",
                    "headers": {"Authorization": "Bearer ${API_SECRET_TOKEN}"},
                }
                for op in ("authorize", "capture", "refund", "void", "status")
            ],
        }
        for indent in (2, 4):
            for trailing in ("", "\n", "\r\n"):
                raw = json.dumps(obj, indent=indent, ensure_ascii=False) + trailing
                res = pack(raw, mode="auto")
                self.assertTrue(res.byte_ok)
                self.assertGreater(res.pct, 40.0)
                self.assertLess(res.out_tok, res.src_tok)
                self.assertEqual(unpack(res.out).out, raw)

    def test_verbose_prose_exact_savings(self) -> None:
        prose = (
            "Could you please make sure that the customer_authentication_service validates all "
            "incoming JWT authorization tokens in order to prevent unauthorized access? "
            "In addition to validating JWT authorization tokens, please make sure that the "
            "customer_authentication_service logs every failed verification as well as forwarding "
            "valid requests to the downstream_billing_service. On the other hand, due to the fact that "
            "the downstream_billing_service rejects malformed headers, there should be no unvalidated "
            "payloads sent to the downstream_billing_service, whether or not debug mode is active."
        )
        res = pack(prose, mode="exact")
        self.assertTrue(res.byte_ok)
        self.assertGreaterEqual(res.saved, 15)
        self.assertLess(res.out_tok, res.src_tok)
        rt = check(prose, mode="exact")
        self.assertTrue(rt.ok)
        self.assertEqual(rt.src_sha256, rt.out_sha256)

    def test_large_mixed_spec_exact_savings(self) -> None:
        spec = "\n".join(
            [
                f"Endpoint {i}: POST https://api.enterprise.example.com/v3/workspaces/default/deployments "
                "must validate authorization_bearer_token_claims and verify schema_validation_policy_v2 "
                "in order to guarantee zero_downtime_rollout_safety across all cluster_worker_nodes."
                for i in range(1, 10)
            ]
        )
        res = pack(spec, mode="exact")
        self.assertTrue(res.byte_ok)
        self.assertGreater(res.pct, 45.0)
        self.assertEqual(unpack(res.out).out, spec)

    def test_logs_and_paths_uni_mode(self) -> None:
        lines = [
            f"2026-12-08T17:40:0{i}Z INFO [C:/Users/msabh/Downloads/Prompt Compressor/services/worker_pool.py] "
            f"Processed batch_id=batch_2026_12_08_{i} status=SUCCESS_VERIFIED"
            for i in range(8)
        ]
        raw = "\n".join(lines)
        res = pack(raw, mode="uni")
        self.assertEqual(res.mode, "uni")
        self.assertEqual(res.static_n, 0)
        self.assertGreater(res.pct, 35.0)
        self.assertEqual(unpack(res.out).out, raw)

    def test_adversarial_sigils_headers_and_escapes(self) -> None:
        samples = [
            "@ZAP1[§0=fake|S]\nFake body §0 \\n \\| \\]",
            "@ZAP1[R]\nAlready wrapped!",
            "Contains all sigils § ¤ ¦ ¨ ° and §§ and static symbols → ≠ ≥ ≤ ∵ and phrases in order to test escaping in order to pass § ¤ ¦ ¨ ° checks! " * 3,
            "Line with literal \\n backslash-n and | pipe and ] bracket and actual\nnewline and \r\nCRLF! " * 4,
            "Emoji 🚀 Unicode العربية 中文 日本語 with repeated segment_identifier_alpha_beta_gamma " * 5,
            "¤Already starts with short prefix and has no compression",
        ]
        for s in samples:
            for mode in ("exact", "ail", "uni", "short", "raw"):
                res = pack(s, mode=mode)
                self.assertTrue(res.byte_ok, f"Failed for mode={mode}, sample={s[:40]!r}")
                self.assertEqual(unpack(res.out).out, s)

    def test_short_exact_saves_tokens_on_short_sentences(self) -> None:
        short_samples = [
            (
                "create an plugin in which it the text is converted into ai undersdanbale language "
                "and which results in less token usage but the output should exactly match the input "
                "given by the use and the the plugin should first convert the given text and then "
                "should give the generated text to ai agent and there should be no data loss and it "
                "should give u the exact meaning which the user provides"
            ),
            "Could you please make sure that the data in the table is not lost when converted into JSON?",
            "Please check the logs in the service and the config in order to verify there is no error.",
        ]
        for s in short_samples:
            res = pack(s, mode="short")
            self.assertTrue(res.byte_ok)
            self.assertGreater(res.saved, 0)
            self.assertEqual(unpack(res.out).out, s)

    def test_sem_and_ultra_preserve_meaning_and_entities(self) -> None:
        short_sentence = (
            "Could you please help me by fixing the bug in `src/auth_handler.py` as soon as possible, "
            "and make sure that there should be no breaking changes to `validate_jwt_token` or port 8080?"
        )
        sem = pack(short_sentence, mode="sem")
        self.assertTrue(sem.sem_ok)
        self.assertFalse(sem.byte_ok)
        self.assertGreater(sem.pct, 20.0)
        self.assertIn("`src/auth_handler.py`", sem.out)
        self.assertIn("`validate_jwt_token`", sem.out)
        self.assertIn("8080", sem.out)
        self.assertIn("no", sem.out.lower())

        all_modes = cmp(short_sentence)
        self.assertIn("exact", all_modes)
        self.assertIn("short", all_modes)
        self.assertIn("sem", all_modes)
        self.assertIn("ultra", all_modes)
        self.assertGreater(all_modes["sem"]["saved"], 0)
        self.assertGreater(all_modes["auto"]["saved"], 0)

    def test_sem_preserves_identifiers_uppercase_letters_and_code(self) -> None:
        text = (
            "Please compare Option A and Option B in order to make sure that "
            "for a in items: runs without errors and converts from a to b."
        )
        res = pack(text, mode="auto")
        self.assertTrue(res.sem_ok)
        self.assertIn("Option A", res.out)
        self.assertIn("Option B", res.out)
        self.assertIn("for a in items:", res.out)
        self.assertIn("from a to b", res.out)
        self.assertIn("without", res.out)

    def test_sem_reference_prompt_high_compression(self) -> None:
        prompt = (
            "https://www.instagram.com/reels/DfkAMx-Nulr/ use this reference and create an exact "
            "reel like this use more photos and the transitions should look good and perfect and "
            "the video should be in the highest qualtiy"
        )
        res = pack(prompt, mode="auto")
        self.assertTrue(res.sem_ok)
        self.assertGreater(res.pct, 25.0)
        self.assertIn("https://www.instagram.com/reels/DfkAMx-Nulr/", res.out)
        self.assertIn("exact", res.out)
        self.assertIn("photos", res.out)
        self.assertIn("transitions", res.out)
        self.assertIn("perfect", res.out)
        self.assertIn("quality", res.out)

    def test_randomized_fuzz_round_trip(self) -> None:
        rng = random.Random(42)
        vocab = [
            "in order to",
            "make sure that",
            "customer_authentication_service",
            "https://api.example.com/v2/items",
            "§",
            "¤",
            "→",
            "\\n",
            "|",
            "]",
            "\n",
            "  ",
            "as well as",
            "due to the fact that",
            "token_budget_limit",
            "alpha",
            "beta",
        ]
        for _ in range(40):
            s = " ".join(rng.choice(vocab) for _ in range(rng.randint(15, 70)))
            res = pack(s, mode="exact")
            self.assertTrue(res.byte_ok)
            self.assertEqual(unpack(res.out).out, s)


if __name__ == "__main__":
    unittest.main()
