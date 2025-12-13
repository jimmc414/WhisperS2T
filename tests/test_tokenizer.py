import os
import sys
import unittest
from unittest.mock import MagicMock

# Add the project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from whisper_s2t.backends.tokenizer_base import Tokenizer

class TestTokenizerBase(unittest.TestCase):
    def setUp(self):
        self.mock_internal_tokenizer = MagicMock()
        self.mock_internal_tokenizer.token_to_id.side_effect = lambda x: 123 if x else 0
        self.mock_internal_tokenizer.encode.return_value.ids = [10, 11, 12]
        self.mock_internal_tokenizer.decode.return_value = "decoded text"
        self.mock_internal_tokenizer.decode_batch.return_value = ["decoded text"]

        self.tokenizer = Tokenizer(self.mock_internal_tokenizer, multilingual=True)

    def test_special_tokens(self):
        # Access properties to trigger cached_property
        _ = self.tokenizer.transcribe
        self.mock_internal_tokenizer.token_to_id.assert_any_call("<|transcribe|>")

        _ = self.tokenizer.sot
        self.mock_internal_tokenizer.token_to_id.assert_any_call("<|startoftranscript|>")

    def test_encode(self):
        ids = self.tokenizer.encode("text")
        self.assertEqual(ids, [10, 11, 12])
        self.mock_internal_tokenizer.encode.assert_called_with("text", add_special_tokens=False)

    def test_decode(self):
        # Tokenizer.eot is used in decode
        self.mock_internal_tokenizer.token_to_id.return_value = 999
        text = self.tokenizer.decode([10, 11, 999, 12])
        # Should filter out token >= eot (999)
        # 12 < 999, so it should be included?
        # The logic is: text_tokens = [token for token in tokens if token < self.eot]
        # if eot is 999, then 10, 11, 12 are kept.

        # We need to verify what is passed to internal decode
        self.mock_internal_tokenizer.decode.assert_called()
        args = self.mock_internal_tokenizer.decode.call_args[0][0]
        self.assertEqual(args, [10, 11, 12])

if __name__ == '__main__':
    unittest.main()
