function [value, meanRP] = value3S_FD_LCH(params)
% Equity price-payout ratio Q and risk premium for 3-state learning, solved
% in Lamperti log-odds via normalized Cole-Hopf on coarse and fine grids
%   input: params (struct)  sigB,reset,timePref,CRRA,X,piX,quiet
%   output: value (n x 5) [P1, P2, Q, vol, phi] at the fine-grid nodes
%             (scattered in P; phi = stationary weights of those nodes)
%           meanRP  mean risk premium CRRA*<vol^2>
% Summary lines: Richardson-projected meanRP in bps for continuous grid
%                [meanRP bps, mean vol %, RMS vol %, harmonic Q, mean Q]
% Method: Lamperti log-odds y = log([P1 P3]/P2) make belief noise constant
% and rank one along beta = (X([1 3]) - X(2))/sigB. Shearing y = s*beta +
% t*eT (eT orthogonal to beta) gives 1-D diffusion in s and upwind drift in
% t (proper Markov generator). Cole-Hopf R = (Q/INITQ)^(1-2*gamma) yields a
% convex M-matrix system solved by monotone pure Newton on the coarse grid
% and adaptive chord Newton (reusing LU) on the warm-started fine grid.
% Error is first order in t spacing, justifying Richardson projection
NT = 2000;   % NT=500 suffices for projection
p = params;
coarse = solveOnGrid(p, max(round(NT / 8), 200), []);
fine   = solveOnGrid(p, NT, coarse);
meanRP = fine.meanRP;
[Q, vol, phi] = deal(fine.Q, fine.vol, fine.phi);
value = [fine.P, Q, vol, phi];
if ~(isfield(p, 'quiet') && p.quiet)
    [mVol,harmQ,meanQ] = deal(vol' * phi, 1/(1./Q' * phi), Q' * phi);
    mRP = meanRP + fine.hT/(coarse.hT-fine.hT) * (meanRP - coarse.meanRP);
    fprintf(' projected <rp> = %.2f bps for continuous grid\n', 1e4*mRP);
    disp([1e4 * meanRP,1e2 * mVol,1e2 * sqrt(meanRP/p.CRRA), harmQ,meanQ]); 
end
end

% ======================================================================= %
function res = solveOnGrid(p, nT, warmStart)
INITQ=25; PMIN=1e-6; nS=150; TOL=1e-6; MAXITER=50; QSTARTS=[25,10,5,2,1];
eta = 2 * p.CRRA - 1;
% Sheared coordinates y = s*beta + t*eT covering min(P) >= PMIN
beta = (p.X([1 3]) - p.X(2))' / p.sigB;
betaSq = beta' * beta;
eT = [-beta(2); beta(1)] / sqrt(betaSq);
sBounds = axisBounds(beta / betaSq);
tBounds = axisBounds(eT);
sAxis = linspace(sBounds(1), sBounds(2), nS);
tAxis = linspace(tBounds(1), tBounds(2), nT);
hS = sAxis(2) - sAxis(1);
hT = tAxis(2) - tAxis(1);
y1 = sAxis' * beta(1) + tAxis * eT(1);
y2 = sAxis' * beta(2) + tAxis * eT(2);
e1 = exp(y1);  
e2 = exp(y2);
invS = 1 ./ (1 + e1 + e2);
isActive = min(min(e1, e2), 1) .* invS >= PMIN;
n = nnz(isActive);
mask = false(nS + 2, nT + 2);
mask(2:end-1, 2:end-1) = isActive;
center = find(mask);
node = zeros(nS + 2, nT + 2);
node(center) = 1:n;
nbr = node(center + [1, -1, nS + 2, -(nS + 2)]);  % +s, -s, +t, -t
hasUp = nbr(:, 1) > 0;  
hasDn = nbr(:, 2) > 0;
y = [y1(isActive), y2(isActive)];
P = [e1(isActive), ones(n, 1), e2(isActive)] .* invS(isActive);
E = P * p.X';
% Belief drift in log-odds, projected onto s and t
alpha = p.reset * (p.piX([1 3]) ./ P(:, [1 3]) - p.piX(2) ./ P(:, 2)) ...
      - (beta' / (2 * p.sigB)) .* (p.X([1 3]) + p.X(2) - 2 * E);
alphaS = alpha * beta / betaSq;
alphaT = alpha * eT;
% Build shared upwind t-generator once (<= 1 off-diagonal per row)
posT = alphaT > 0;
colT = nbr(:, 4);  colT(posT) = nbr(posT, 3);
rateT = abs(alphaT) / hT;
keepT = colT > 0 & rateT > 0;
rowT = find(keepT);  rT = rateT(keepT);
genT = sparse([rowT; rowT], [colT(keepT); rowT], [rT; -rT], n, n);
genPhys = genT + sGen(alphaS, 0);
% Stationary weights: left null vector of genPhys, anchored at mean belief
[~, anchor] = min(sum((y - log(p.piX([1 3]) / p.piX(2))).^2, 2));
genPhys(:, anchor) = 0;  genPhys(anchor, anchor) = 1;
res.phi = max(genPhys' \ double((1:n)' == anchor), 0);
res.phi = res.phi / sum(res.phi);
% Cole-Hopf linear operator and Newton / chord-Newton solve
r0 = p.timePref + 0.5 * eta * p.sigB^2 - E;
linOp = genT + sGen(alphaS - eta * p.sigB, eta * r0);
if ~isempty(warmStart)
    nTc = numel(warmStart.tAxis);
    rCoarse = NaN(nS, nTc);
    rCoarse(warmStart.isActive) = warmStart.R;
    rCoarse = fillmissing(rCoarse, 'nearest', 2);
    u = linspace(1, nTc, nT);
    idx = min(floor(u), nTc - 1);
    wt = u - idx;
    rFine = (1 - wt) .* rCoarse(:, idx) + wt .* rCoarse(:, idx + 1);
    R = rFine(isActive);
    R(isnan(R)) = 1;
    [R, ok] = solveR(R, true, 20);
else
    for qStart = QSTARTS
        [R, ok] = solveR((qStart/INITQ)^(-eta) *ones(n, 1), false,MAXITER);
        if ok, break; end
    end
end
if ~ok, error('value3S_FD_LCH did not converge on nT = %d grid', nT); end
res.Q = INITQ * R.^(-1 / eta);
logQ = log(res.Q);
up = nbr(:, 1);  up(~hasUp) = find(~hasUp);
dn = nbr(:, 2);  dn(~hasDn) = find(~hasDn);
res.vol = p.sigB + (logQ(up) - logQ(dn)) ./ (max(hasUp+hasDn, 1) * hS);
res.meanRP = p.CRRA * (res.phi' * res.vol.^2);
[res.P, res.hT, res.tAxis, res.isActive, res.R] = ...
                     deal(P(:, 1:2), hT, tAxis, isActive, R);

    function [R, ok] = solveR(R, useChord, maxIt)
    ok = false;  needFac = true;  err = Inf;
    c = eta / INITQ;  
    cJac = 2 * p.CRRA / INITQ;
    for iter = 1:maxIt
        rPow = R.^(1 / eta);
        F = linOp * R - c * (R .* rPow);
        eNew = max(abs(F) ./ R);
        if eNew < TOL, ok = true; return; end
        if useChord
            if needFac || eNew > 0.9 * err
                dJ = decomposition(linOp - spdiags(cJac*rPow,0,n,n), 'lu');
                needFac = false;
            end
            Rnew = R - dJ \ F;
        else
            Rnew = R - (linOp - spdiags(cJac * rPow, 0, n, n)) \ F;
        end
        R = max(Rnew, 0.5 * R);
        err = eNew;
    end
    end

    function gs = sGen(vS, diagAdd)
    % Tridiagonal s-generator (central where stable, else upwind) + diagAdd
    % ±s neighbours are in adjacent rows
    a = 0.5 / hS^2;
    ctr = abs(vS) * hS <= 1;
    upS = a + max(vS, 0) / hS;
    dnS = a + max(-vS, 0) / hS;
    upS(ctr) = a + vS(ctr) / (2 * hS);
    dnS(ctr) = a - vS(ctr) / (2 * hS);
    upS(~hasUp) = 0;  dnS(~hasDn) = 0;
    gs = spdiags([circshift(dnS, -1), -(upS + dnS) + diagAdd, ...
                  circshift(upS, 1)], -1:1, n, n);
    end

    function bounds = axisBounds(w13)
    w = [w13(1), -(w13(1) + w13(2)), w13(2)];
    [~, k] = max(abs(w));
    wk = w(k);  w(k) = [];
    pHi = 1 - 2 * PMIN;
    v1 = wk * log(pHi / PMIN);
    pa = min(max(-(1 - PMIN) * w(1) / wk, PMIN), pHi);
    v2 = wk * log(PMIN) + w(1) * log(pa) + w(2) * log(1 - PMIN - pa);
    bounds = sort([v1, v2]);
    end
end