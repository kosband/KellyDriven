function [value, meanRP, R] = value2S_FD_LCH(params, R0)
% Equity price-payout ratio Q and risk premium for 2-state learning, solved
% in log-odds log(p/(1-p)) via normalized Cole-Hopf R = (Q/INITQ)^(-eta)
%   input: params (struct)  sigB,reset,timePref,CRRA,X,piX,quiet
%          R0 [] (N x 1) warm start, e.g. R output at nearby parameters
%   output: value (N x 4) [prob, Q, vol, phi] on uniform p grid
%           meanRP  mean risk premium CRRA*<vol^2>
%           R (N x 1) Cole-Hopf solution on log-odds grid, for warm starts
% Summary line: [meanRP bps, mean vol %, RMS vol %, harmonic Q, mean Q]
N=3000; LOGMAX=12; MAXITER=50; TOL=1E-8; INITQ=25; QSTARTS=[25,10,5,2,1];
p = params;
eta = 2 * p.CRRA - 1;
beta = (p.X(2) - p.X(1)) / p.sigB;
ell = linspace(-LOGMAX, LOGMAX, N)';
dl = ell(2) - ell(1);
prob = 1 ./ (1 + exp(-ell));
E = p.X(1) + prob * (p.X(2) - p.X(1));
phi = stationaryDist2S(beta^2 / p.reset, p.piX(2), prob);
% Cole-Hopf generator (central where stable, else upwind; zero-flux ends)
v = p.reset * (p.piX(2) - prob) ./ (prob .* (1 - prob)) ...
       + 0.5 * beta^2 * (2 * prob - 1) - eta * p.sigB * beta;
a = 0.5 * (beta / dl)^2;
sup = a + max(v, 0) / dl;  sub = a + max(-v, 0) / dl;
ctr = abs(v) * dl <= 0.99 * beta^2;
sup(ctr) = a + v(ctr) / (2 * dl);  sup(N) = 0;
sub(ctr) = a - v(ctr) / (2 * dl);  sub(1) = 0;
r0 = p.timePref + 0.5 * eta * p.sigB^2 - E;
linOp = spdiags([circshift(sub, -1), -(sub + sup) + eta * r0, ...
                 circshift(sup, 1)], -1:1, N, N);
% Newton: Try warm start R0, then monotone cold start
ok = false;
if nargin > 1 && numel(R0) == N, [R, ok] = newtonSolve(R0(:), 10); end
for qStart = QSTARTS
    if ok, break; end
    [R, ok] = newtonSolve((qStart/INITQ)^(-eta) * ones(N, 1), MAXITER);
end
if ~ok, error('value2S_FD_LCH did not converge'); end
Q = INITQ * R.^(-1 / eta);
vol = p.sigB + beta * gradient(log(Q), dl);
meanRP = p.CRRA * (phi' * vol.^2);
pOut = (0.5:N)' / N;  % Resample onto uniform probability grid
lOut = log(pOut ./ (1 - pOut));
value = [pOut, exp(interp1(ell, log(Q), lOut)), ...
         interp1(ell, vol, lOut, 'pchip'), ...
         stationaryDist2S(beta^2 / p.reset, p.piX(2), pOut)];
if ~(isfield(p, 'quiet') && p.quiet)
    [mVol,harmQ,meanQ] = deal(vol' * phi, 1/(1./Q' * phi), Q' * phi);
    disp([1e4 * meanRP, 1e2 *mVol, 1e2 *sqrt(meanRP/p.CRRA), harmQ,meanQ]);
end

    function [R, ok] = newtonSolve(R, maxIt)
    ok = false;
    c = eta / INITQ;  
    cJac = 2 * p.CRRA / INITQ;
    for iter = 1:maxIt
        rPow = R.^(1 / eta);
        F = linOp * R - c * (R .* rPow);
        dR = -(linOp - spdiags(cJac * rPow, 0, N, N)) \ F;
        R = max(R + dR, 0.5 * R);
        if max(abs(dR) ./ R) < TOL, ok = true; return; end
    end
    end
end