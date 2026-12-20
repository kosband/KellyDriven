function e = simEndogRisk(params)
% Simulate payout growth and equity pricing for 2-state or 3-state model
%   dX = mu dt + sigB dW, drift mu resets at rate reset to a draw from piX
%   input: params (struct)  sigB,reset,timePref,CRRA,X,piX,quiet
%   output: e (struct) params + sim (struct) daily div,E,V,Q,vol,ret
%              + value  pricing grid from value2S_FD_LCH or value3S_FD
%              + stats  statistics from rollVolMetrics
DAYS=250; YEARS=4E4;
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
e.sim = struct('div',div,'E',E,'V',V,'Q',Q,'vol',vol,'ret',ret);
e.stats = rollVolMetrics(ret);