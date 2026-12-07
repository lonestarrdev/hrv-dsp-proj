function [tBeat, ibi, valid] = troughBeats(x, fs, maSec, kProm)
%TROUGHBEATS  Logan's trough beat detector with the three HRV safeguards.
%   [tBeat, ibi, valid] = troughBeats(x, fs)           % defaults: 0.25 s MA, kProm 0.5
%   [tBeat, ibi, valid] = troughBeats(x, fs, maSec, kProm)
%
%   x      raw BVP (column vector), fs sample rate (64 for the E4)
%   tBeat  beat times in seconds (trough of each pulse, sub-sample refined)
%   ibi    beat intervals in seconds, ibi(i) = tBeat(i+1) - tBeat(i)
%   valid  logical mask: use only ibi(valid) for HRV
%
%   Same steps as before (band-pass, moving average, troughs), plus:
%     1. minimum gap   : no two beats closer than 0.33 s (180 bpm)
%     2. minimum depth : trough prominence >= kProm x local RMS of the signal
%     3. interval check: ibi must be 0.33-1.5 s and within 20% of the local median
%   Mirrors detect_troughs_safe() + reject_intervals() in beats.py.
%   Needs only the Signal Processing Toolbox (butter, filtfilt, findpeaks).

if nargin < 3 || isempty(maSec), maSec = 0.25; end
if nargin < 4 || isempty(kProm), kProm = 0.5;  end
x = x(:);

% Band-pass 0.5-8 Hz, zero phase (so trough times are not shifted)
[b, a] = butter(4, [0.5 8]/(fs/2), 'bandpass');
x = filtfilt(b, a, x);

% Moving average (centred). 0.25 s -> first null at 4 Hz, keeps HR up to ~180 bpm
y = movmean(x, round(maSec*fs));

% Local amplitude: RMS over 4 s after removing the slow baseline
w   = round(4*fs);
env = sqrt(movmean((y - movmean(y, w)).^2, w));

% Safeguards 1 and 2: troughs of y = peaks of -y
[~, locs, ~, prom] = findpeaks(-y, 'MinPeakDistance', round(0.33*fs));
keep = prom >= kProm * env(locs);
locs = locs(keep);

% Sub-sample refinement (parabola through the trough and its neighbours)
locs = locs(locs > 1 & locs < numel(y));
ym = y(locs-1); y0 = y(locs); yp = y(locs+1);
den = ym - 2*y0 + yp;
delta = zeros(size(locs));
nz = den ~= 0;
delta(nz) = 0.5 * (ym(nz) - yp(nz)) ./ den(nz);
tBeat = (locs - 1 + delta) / fs;          % MATLAB index 1 = time 0

% Safeguard 3: interval check
ibi   = diff(tBeat);
valid = ibi >= 0.33 & ibi <= 1.5;
med   = nan(size(ibi));
h = 5;                                     % +/- 5 intervals = 11-interval median
for i = 1:numel(ibi)
    j = max(1, i-h):min(numel(ibi), i+h);
    v = ibi(j); v = v(valid(j));
    if ~isempty(v), med(i) = median(v); end
end
valid = valid & abs(ibi - med) <= 0.2 * med;
end
