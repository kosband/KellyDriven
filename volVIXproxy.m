function [volVix, decay, corrMonth, stdCM] = volVIXproxy(sim)
% Proxy for log VIX: half log of expected next-month variance given Q today
% estimated in equal-population bins of Q. Not used in the paper.
% CAUTION: Exact only for 2 states, where vol is monotone in Q and pHi. 
% For 3 states, it overstates persistence (monthly autocorr ~0.80 vs ~0.67
%   when conditioned on full beliefs)
%   input: sim (struct) fields vol, Q, e.g. from simEndogRisk
%   output: volVix (1 x 6) vol of diff(log VIX proxy) at 0,1,2,4,8,16 mos
%           decay  slope of volVix over the 5 monthly horizons
%           corrMonth  monthly autocorr
%           stdCM    std dev of corrMonth across HISTYRS samples
DAYS=250; MONTH=21; HISTYRS=98; NBINS=1000;
v2 = double(sim.vol).^2;
cv = cumsum([0; 0.5 * (v2(1:end-1) + v2(2:end))]);  % trapezoidal approx
fwdVar = (cv(MONTH+1:end) - cv(1:end-MONTH)) / MONTH;
Q = double(sim.Q(1:end-MONTH));
bin = discretize(Q, quantile(Q, linspace(0,1,NBINS+1)));  % same # per bin
meanQ = accumarray(bin, Q, [], @mean);
meanVar = accumarray(bin, fwdVar, [], @mean);
lvp = interp1(meanQ, 0.5 * log(meanVar), Q,'pchip','extrap'); % logVixProxy
volDiff = @(nd) sqrt(DAYS/nd) * std(lvp(1+nd:end) - lvp(1:end-nd));
volVix = arrayfun(volDiff, [1, MONTH*2.^(0:4)]);
coef = polyfit(1:5, volVix(2:end), 1);
decay = coef(1);
try  % corr() needs Statistics Toolbox so test it
    autocor = @(v) corr(v(1:end-MONTH), v(MONTH+1:end));
    autocor(randn(3*MONTH,1));   % corr() needs Statistics Toolbox
catch  % else use 2nd element of corrcoef()
    r12 = @(c) c(2);   % alternative work w/o Statistics Tollbox
    autocor = @(v) r12(corrcoef(v(1:end-MONTH), v(MONTH+1:end))); 
end
corrMonth = autocor(lvp);
nHist = DAYS * HISTYRS;  nSample = floor(numel(lvp) / nHist);
lvps = reshape(lvp(1:nHist*nSample), nHist, nSample);
stdCM = std(arrayfun(@(i) autocor(lvps(:,i)), 1:nSample));