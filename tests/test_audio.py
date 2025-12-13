import os
import sys
import unittest
from unittest.mock import patch, MagicMock
import subprocess

# Add the project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from whisper_s2t.audio import load_audio

class TestAudio(unittest.TestCase):

    @patch('whisper_s2t.audio.wave')
    def test_load_audio_wav_success(self, mock_wave):
        # Mock wave.open to simulate a valid WAV file
        mock_wf = MagicMock()
        mock_wf.getframerate.return_value = 16000
        mock_wf.getnchannels.return_value = 1
        mock_wf.getnframes.return_value = 16000 # 1 second
        # Generate dummy 16-bit PCM data (all zeros)
        mock_wf.readframes.return_value = b'\x00\x00' * 16000

        mock_wave.open.return_value.__enter__.return_value = mock_wf

        audio = load_audio('test.wav', sr=16000)

        self.assertEqual(len(audio), 16000)
        mock_wave.open.assert_called_with('test.wav', 'rb')

    @patch('whisper_s2t.audio.subprocess.run')
    @patch('whisper_s2t.audio.wave')
    @patch('whisper_s2t.audio.tempfile.TemporaryDirectory')
    def test_load_audio_ffmpeg_fallback(self, mock_tempdir, mock_wave, mock_subprocess_run):
        # Setup mocks for the fallback path
        # 1. wave.open raises exception initially (not a valid wav or wrong format)

        # 2. Setup temp dir
        mock_tempdir.return_value.__enter__.return_value = '/tmp/mock'

        # 3. Setup subprocess.run to succeed
        mock_subprocess_run.return_value.returncode = 0

        # 4. Setup wave.open for the converted file
        mock_converted_wf = MagicMock()
        mock_converted_wf.getnframes.return_value = 16000
        # Fix: readframes must return bytes, not MagicMock
        mock_converted_wf.readframes.return_value = b'\x00\x00' * 16000

        # We need to explicitly mock the wave.open to return a context manager that returns mock_converted_wf
        # The first call to wave.open fails, the second one succeeds.

        def wave_open_side_effect(filename, mode):
             if filename == 'input.mp3':
                 raise Exception("Not a wav")

             # Success case for tmp.wav
             cm = MagicMock()
             cm.__enter__.return_value = mock_converted_wf
             return cm

        mock_wave.open.side_effect = wave_open_side_effect

        load_audio('input.mp3', sr=16000)

        # Verify subprocess.run was called with correct arguments (list format)
        mock_subprocess_run.assert_called()
        args = mock_subprocess_run.call_args[0][0]

        self.assertIsInstance(args, list)
        self.assertEqual(args[0], 'ffmpeg')
        self.assertIn('input.mp3', args)
        self.assertIn('-af', args)
        self.assertIn('/tmp/mock/tmp.wav', args)

    @patch('whisper_s2t.audio.subprocess.run')
    def test_load_audio_ffmpeg_injection_prevention(self, mock_subprocess_run):
        # We want to ensure that even with a malicious filename, it's passed as an argument, not interpreted by shell
        filename = 'input"; rm -rf /; ".mp3'

        # Force exception in first block
        with patch('whisper_s2t.audio.wave.open', side_effect=Exception("Fail")):
             with patch('whisper_s2t.audio.tempfile.TemporaryDirectory') as mock_temp:
                mock_temp.return_value.__enter__.return_value = '/tmp'
                # Mock successful wave read for the second part so function finishes
                with patch('whisper_s2t.audio.wave.open', create=True) as mock_wave_2:
                     # We only care about the subprocess call here
                     mock_subprocess_run.return_value.returncode = 0

                     mock_wf = MagicMock()
                     mock_wf.readframes.return_value = b'\x00\x00' * 10
                     mock_wave_2.return_value.__enter__.return_value = mock_wf

                     try:
                        load_audio(filename, sr=16000)
                     except:
                        pass # We expect it might fail later in wave.open if we don't mock it perfectly, but we just want to check subprocess args

                mock_subprocess_run.assert_called()
                args = mock_subprocess_run.call_args[0][0]

                # Check that the filename is a single argument in the list
                self.assertIn(filename, args)
                # Ensure shell=True is NOT used (default is False, but good to check we didn't enable it)
                # unittest.mock doesn't capture kwargs defaults easily, but we can check call_args
                kwargs = mock_subprocess_run.call_args[1]
                self.assertFalse(kwargs.get('shell', False))

if __name__ == '__main__':
    unittest.main()
