import torch
from typing import Callable, Optional
from torch import Tensor
from torchaudio.transforms import Spectrogram
from scipy.signal import gammatone, freqz
import numpy as np

class GammaSpectrogram(torch.nn.Module):
    __constants__ = ["sample_rate", "n_fft", "win_length", "hop_length", "pad", "n_bands", "f_min"]

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 400,
        win_length: Optional[int] = None,
        hop_length: Optional[int] = None,
        f_min: float = 0.0,
        f_max: Optional[float] = None,
        pad: int = 0,
        n_bands: int = 128,
        f_order: int = 4,
        window_fn: Callable[..., Tensor] = torch.hann_window,
        power: float = 2.0,
        normalized: bool = False,
        wkwargs: Optional[dict] = None,
        center: bool = True,
        pad_mode: str = "reflect",
        onesided: Optional[bool] = None,
    ) -> None:
        super(GammaSpectrogram, self).__init__()
        torch._C._log_api_usage_once("torchaudio.transforms.MelSpectrogram")

        # Declare Self Variables
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_length = win_length if win_length is not None else n_fft
        self.hop_length = hop_length if hop_length is not None else self.win_length // 2
        self.pad = pad
        self.power = power
        self.normalized = normalized
        self.n_bands = n_bands  # number of gammatone frequency bins
        self.f_order = f_order  # order of the gammatone filter
        self.f_max = f_max if f_max is not None else sample_rate / 2
        self.f_min = f_min
        
        self.spectrogram = Spectrogram(
            n_fft=self.n_fft,
            win_length=self.win_length,
            hop_length=self.hop_length,
            pad=self.pad,
            window_fn=window_fn,
            power=self.power,
            normalized=self.normalized,
            wkwargs=wkwargs,
            center=center,
            pad_mode=pad_mode,
            onesided=True,
        )
        
        # Initialize the gammatone filterbank
        n_fft = self.n_fft // 2 + 1
        fb = self._create_filterbank(n_fft)
        self.register_buffer("fb", fb)

    def _create_filterbank(self, n_fft: int) -> Tensor:
        
        # Transform to ERB scale
        erb_min = 21.4 * np.log10(0.00437 * self.f_min + 1)
        erb_max = 21.4 * np.log10(0.00437 * self.f_max + 1)
        erb_points = torch.linspace(erb_min, erb_max, self.n_bands)
        centre_f = (10**(erb_points / 21.4) - 1) / 0.00437

        n_filters = len(centre_f)
        mag_array = np.zeros((n_filters, n_fft))
        
        for i, freq in enumerate(centre_f):
            b, a = gammatone(freq, ftype='fir', numtaps=n_fft, order=self.f_order, fs=self.sample_rate)
            frequencies, magnitudes = freqz(b, a, worN=n_fft, fs=self.sample_rate)
            mag_array[i] = abs(magnitudes)
        
        # Convert to tensor and transpose for matrix multiplication
        fb = torch.from_numpy(mag_array).T.float()
        return fb

    def forward(self, waveform: Tensor) -> Tensor:
        r"""
        Args:
            waveform (Tensor): Tensor of audio of dimension (..., time).

        Returns:
            Tensor: Gammatone spectrogram of size (..., n_bands, time).
        """
        # Get the regular spectrogram
        specgram = self.spectrogram(waveform)
        
        # Apply gammatone filterbank
        # specgram: [..., n_stft, time]
        # self.fb: [n_stft, n_bands]
        # Result: [..., n_bands, time]
        Gammagram = torch.matmul(specgram.transpose(-1, -2), self.fb).transpose(-1, -2)
        
        return Gammagram
