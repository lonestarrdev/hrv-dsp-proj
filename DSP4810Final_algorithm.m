clc; clear; close all
% copy of DSP4810Final.m changed for beat detection
% needs data/mat/S1.mat (python export_mat.py S1)

fs = 64;
d = load("data/mat/S1.mat");
Xraw   = double(d.bvp(:));            % wrist ppg, 64 hz
rpeaks = double(d.rpeak_times(:));    % ecg beat times (s), ground truth for beat matching

% band-pass 0.5-8 hz, zero phase (was 0.5-2 hz with bandpass())
[b, a] = butter(4, [0.5 8]/(fs/2), "bandpass");
X = filtfilt(b, a, Xraw);

% stretch to look at (s), 180-340 s is the sitting part your old excerpt covered
t0 = 180; t1 = 340;
idx = round(t0*fs)+1 : round(t1*fs);
x = X(idx);
t = (idx' - 1) / fs;

%% autocorrelation heart rate (fixed)
% 8 s windows every 2 s, positive lags only, first peak between 0.33 and 1.5 s, lag not index
win = 8*fs; step = 2*fs;
lo = round(0.33*fs); hi = round(1.5*fs);
starts = 1:step:numel(x)-win+1;
hr = nan(size(starts));
for n = 1:numel(starts)
    w = x(starts(n):starts(n)+win-1);
    w = w - mean(w);                    % no rectification
    rxx = xcorr(w, hi+1, "biased");
    rpos = rxx(hi+2:end) / rxx(hi+2);   % rpos(1) = lag 0
    [~, locs] = findpeaks(rpos(lo+1:hi+1));
    if isempty(locs), continue; end
    lag = locs(1) + lo - 1;             % first peak, in samples
    hr(n) = 60*fs/lag;
end
tHR = t(1) + (starts - 1 + win/2)/fs;


%% troughs with safeguards
y = movmean(x, round(0.25*fs));                         % your moving average
env = sqrt(movmean((y - movmean(y, 4*fs)).^2, 4*fs));   % local signal level
[~, locs, ~, prom] = findpeaks(-y, "MinPeakDistance", round(0.33*fs));  % 1: min gap 0.33 s
locs = locs(prom >= 0.5*env(locs));                     % 2: min depth
tBeat = t(locs);                                        % beat times (s)

ibi = diff(tBeat);                                      % 3: interval check
valid = ibi >= 0.33 & ibi <= 1.5;
med = movmedian(ibi, 11);
valid = valid & abs(ibi - med) <= 0.2*med;

figure
plot(t, y); hold on; grid on; grid minor
plot(tBeat, y(locs), "rv")
xlabel("time, s"); title(sprintf("PPG troughs: %d beats", numel(tBeat)))
% heart rate measured from troughs
tHR2 = diff(tBeat); hr2 = 60./tHR2;

figure
plot(tHR, hr); grid on; grid minor; hold on;
plot(tBeat(1:end-1), hr2); legend("Autocorrelation","Trough Detection")
xlabel("time, s"); ylabel("HR, bpm");
title("Comparison of Heart Rate Measurements")

dd = diff(ibi); ok = valid(1:end-1) & valid(2:end);
rr = diff(rpeaks(rpeaks >= t0 & rpeaks < t1));
fprintf("ppg: %d beats, RMSSD %.1f ms\n", numel(tBeat), 1000*sqrt(mean(dd(ok).^2)));
fprintf("ecg: %d beats, RMSSD %.1f ms\n", numel(rr)+1, 1000*sqrt(mean(diff(rr).^2)));

% beat matching: tBeat (ppg) vs rpeaks (ecg). note the wrist trails the chest by
% ~1.46 s here and the gap drifts over the recording, so the delay has to be re-found
% every minute or so before pairing beats
