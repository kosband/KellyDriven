function e = simEndogRisk(params)
% Simulate payout growth and equity pricing for 2-state or 3-state model
%   dX = mu dt + sigB dW, drift mu resets at rate reset to a draw from piX
%   input: params (struct)  sigB,reset,timePref,CRRA,X,piX,quiet   
%   output: e (struct) params + sim (struct) daily div,E,V,Q,vol,ret
%              + value  pricing grid from value2S_FD_LCH or value3S_FD
%              + stats (1 x 4) std and 5th pctile of rolling monthly vol,
%                    monthly autocorr of log rolling vol and log VIX proxy
%              + vix (struct) vol (1 x 6) vol of log VIX proxy changes over
%                    1 day and 1,2,4,8,16 months, decay  slope of vol over
%                    those 5 horizons, corrMonth  monthly autocorr,
%                    stdCM  its std dev across 100-year histories
DAYS=250; YEARS=4E4; MONTH=21; 
[p, e.params] = deal(params);
nState = numel(p.X);
if nState == 3, e.value = value3S_FD(p); 
else, e.value = value2S_FD_LCH(p); end
nObs = YEARS * DAYS;
% Drift regimes: reset times, then a stationary draw of state per regime
resetDay = 1 - exp(-p.reset / DAYS);
ixReset = cumsum([1; rand(nObs-1, 1) < resetDay]);
ixDrift = 1 + sum(rand(ixReset(end), 1) > cumsum(p.piX(1:end-1)), 2);
driftDay = p.X' / DAYS;
div = driftDay(ixDrift(ixReset)) + (p.sigB / sqrt(DAYS)) * randn(nObs,1);
% Tracking: exact Bayes update on each day's payout, then regime switching
transit = resetDay * repmat(p.piX,nState,1) + (1 - resetDay) * eye(nState);
negHalfInvV = -0.5 * DAYS / p.sigB^2;
[currProb, prob] = deal(p.piX', zeros(nState, nObs));
for k = 1:nObs
    prob(:, k) = currProb;
    postProb = currProb .* exp(negHalfInvV * (div(k) - driftDay).^2);
    currProb = transit' * (postProb / sum(postProb));
end
prob = prob';
% Price/payout Q and price vol from the pricing grid
if nState==3
    [P1, P2] = deal(e.value(:,1), e.value(:,2));
    F = scatteredInterpolant(P1, P2, e.value(:,3), 'linear', 'boundary');
    Q = F(prob(:,1), prob(:,2));
    F.Values = e.value(:,4);
    vol = F(prob(:,1), prob(:,2));
else
    Q = interp1(e.value(:,1), e.value(:,2), prob(:,2), 'pchip');
    vol = interp1(e.value(:,1), e.value(:,3), prob(:,2), 'pchip');
end
E = prob * p.X';
V = prob * p.X'.^2 - E.^2;
ret = log((exp(div) .* [Q(2:end); Q(end)] + (1 + 0.5*div) / DAYS) ./ Q);
% Realized-vol and VIX-proxy statistics
rv = sqrt(DAYS * movmean(ret.^2, MONTH));    % rolling monthly vol
[e.vix.vol, e.vix.decay, e.vix.corrMonth, e.vix.stdCM] = vixProxy();
e.stats = [std(rv), prctile(rv,5), autocor(log(rv)), e.vix.corrMonth];
e.sim = struct('div',div,'E',E,'V',V,'Q',Q,'vol',vol,'ret',ret);
    
    function ac = autocor(v)
    % Correlation of v with itself MONTH days later
    ac = corrcoef(v(1:end-MONTH), v(1+MONTH:end));
    ac = ac(1, 2);
    end

    function [volVix, decay, corrMonth, stdCM] = vixProxy()
    % LogVIXproxy = half log of expected next-month variance given today's
    % belief, estimated in equal-population bins of Q (monotone in belief)
    NBINS=1000; HISTYRS=100;
    cv = cumsum([0; 0.5 * (vol(1:end-1).^2 + vol(2:end).^2)]);  % trapezoid
    fwdVar = (cv(MONTH+1:end) - cv(1:end-MONTH)) / MONTH;
    Qb = Q(1:end-MONTH);
    edges = quantile(Qb, linspace(0,1,NBINS+1)); % equal-population bins
    bin = discretize(Qb, edges);
    meanQ = accumarray(bin, Qb, [], @mean);
    meanVar = accumarray(bin, fwdVar, [], @mean);
    logVixProxy = interp1(meanQ, 0.5 * log(meanVar), Qb, 'pchip','extrap');
    volVix = zeros(1, 6);
    volVix(1) = sqrt(DAYS) * std(diff(logVixProxy));
    for j = 0:4
        nd = MONTH * 2^j;
        volVix(j+2) = sqrt(DAYS / nd) * ...
                    std(logVixProxy(1:end-nd) - logVixProxy(1+nd:end));
    end
    coef = polyfit(1:5, volVix(2:end), 1);
    decay = coef(1);
    corrMonth = autocor(logVixProxy);
    nHist = DAYS * HISTYRS;  
    nSample = floor(numel(logVixProxy )/ nHist);
    lvp = reshape(logVixProxy(1:nHist*nSample), nHist, nSample);
    stdCM = std(arrayfun(@(i) autocor(lvp(:,i)), 1:nSample));
    end

end