clc; clear; close all

Xraw = table2array(readtable("csv/BVP.csv"));
Xraw = Xraw(2e4:3e4);
X = bandpass(Xraw,[0.5 2],64);
X = X-mean(X,"all");
l = 128; N=size(X,1)-1;
for n = 1:(N-l+1)
    rxx = xcorr(X(n:(n+l)).*(X(n:(n+l))>=0));
    if n==100
        figure
        plot(rxx)
    end
    indmax(n) = indLMax(rxx);
end
%Rxx = Rxx(:,1+(l:2*l));
t = (0:N)/64; tau = (0:l)/64;
fm = 64./indmax;
figure
plot(t,X)

figure
plot(fm)

for n=1:N+1
    indmin_deltas(n) = ismember(n,indLMin(X));
end
figure
    plot(0:N,indmin_deltas)
indmin = indLMin(X);
figure
    stem(diff(indLMin(X)))
Xpulse = avgPulse(X,18,26,100);
Xpulse = Xpulse/sum(Xpulse);
figure
plot(Xpulse)
[z,p,k] = tf2zpk(Xpulse,1);
figure
zplane(1,Xpulse')
[b,a] = zp2tf(p,z,1/k);
figure
    zplane(Xpulse',1)

figure
    plot(filter(1,Xpulse,Xpulse))
figure
    semilogy(t,abs(filter(1,Xpulse,X)))

figure
    plot(xcorr(Xpulse,X))

figure
    freqz(Xpulse,1)

function indm = indLMax(x)
    b1 = [0; (x(2:end-1) > x(1:end-2)); 0];
    b2 = [0; (x(3:end) < x(2:end-1)); 0];
    indm = find(b1.*b2,1,"last");
end

function indm = indLMin(x)
    b1 = [0; (x(2:end-1) < x(1:end-2)); 0];
    b2 = [0; (x(3:end) > x(2:end-1)); 0];
    indm = find(b1.*b2);
end

function xp = makePulse(x,l)
    y = (x - min(x,[],"all"))/range(x);
    if size(x,1)>l+1 xp=y(1:l+1);
    else xp = padarray(y,l-size(y,1)+1,"post");
    end
    xp(1)=[];
end

function Xp = avgPulse(X,N1,N2,l)
    indmin = indLMin(X);
    Xp = zeros(l,1)
    for k=N1:N2
        xp(:,k) = makePulse(X(indmin(k):indmin(k+1)),l);
    end
    Xp = sum(xp,2);
end