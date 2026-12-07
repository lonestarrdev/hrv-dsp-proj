% Demo: Logan's trough detector, before and after the HRV safeguards,
% on the same excerpt as DSP4810Final.m (S1, sitting).
clc; clear; close all

fs   = 64;
Xraw = table2array(readtable("BVP.csv"));
Xraw = Xraw(2e4:3e4);

% Before: every local minimum of the 0.5-2 Hz signal (original indLMin approach)
X  = bandpass(Xraw, [0.5 2], fs);
d1 = diff(X(1:end-1)) < 0 & diff(X(2:end)) > 0;   % x(n) < x(n-1) and x(n+1) > x(n)
tOld   = (find(d1) + 1 - 1) / fs;
ibiOld = diff(tOld);

% After: with safeguards
[tNew, ibiNew, valid] = troughBeats(Xraw, fs);

d    = diff(ibiNew);
both = valid(1:end-1) & valid(2:end);   % successive differences need two good intervals
fprintf('Before: %d beats, RMSSD %.1f ms (no rejection)\n', numel(tOld), 1000*sqrt(mean(diff(ibiOld).^2)));
fprintf('After : %d beats, %d of %d intervals kept, RMSSD %.1f ms\n', ...
        numel(tNew), sum(valid), numel(valid), 1000*sqrt(mean(d(both).^2)));
% From S1.pkl R-peaks over the same stretch (wrist trails chest by ~1.46 s here)
fprintf('ECG   : 125 beats, RMSSD 121.3 ms (DaLiA R-peaks, same stretch)\n');

t = (0:numel(Xraw)-1)/fs;
figure
subplot(2,1,1)
plot(t, X); hold on
plot(tOld, interp1(t, X, tOld), 'rv', 'MarkerSize', 4)
title(sprintf('Before: every dip is a beat (%d)', numel(tOld))); xlim([0 60])
subplot(2,1,2)
[bb, aa] = butter(4, [0.5 8]/(fs/2), 'bandpass');
y = movmean(filtfilt(bb, aa, Xraw), round(0.25*fs));
plot(t, y); hold on
plot(tNew, interp1(t, y, tNew), 'g^', 'MarkerSize', 4)
title(sprintf('After: safeguards (%d beats)', numel(tNew))); xlim([0 60]); xlabel('time, s')
