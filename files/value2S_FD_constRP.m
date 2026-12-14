function [value, meanRP] = value2S_FD_constRP(params, meanRP)
% Equity price-payout ratio Q for 2-state learning w CONSTANT risk premium
% Same grid, generator and outputs as value2S_FD_LCH, but the pricing
% equation is linear, so one sparse solve replaces Newton and Cole-Hopf:
%   (timePref+rp-E-sigB^2/2) Q = 1 + (drift+sigB*beta) Q' +(beta^2/2) Q''
% with derivatives in log-odds ell = log(p/(1-p)).
%   input: params (struct)  sigB,reset,timePref,CRRA,X,piX,quiet
%          meanRP [] constant premium to price at
%   output: value (N x 4) [prob, Q, vol, phi] on uniform p grid
%           meanRP  CRRA*<vol^2> at the premium used
% Summary line: [meanRP bps, mean vol %, RMS vol %, harmonic Q, mean Q]
N=3000; LOGMAX=12; RSCAN=0.151:-0.01:0.001;
p = params;
beta = (p.X(2) - p.X(1)) / p.sigB;
ell = linspace(-LOGMAX, LOGMAX, N)';
dl = ell(2) - ell(1);
prob = 1./(1 + exp(-ell));
E = p.X(1) + prob * (p.X(2) - p.X(1));
% Drift of log-odds (Ito): reset term + Bayesian curvature term
drift = p.reset * (p.piX(2) - prob) ./ (prob .* (1 - prob)) ...
                + 0.5 * beta^2 * (2 * prob - 1);
phi = stationaryDist2S(beta^2/p.reset, p.piX(2), prob);
% Pricing generator: belief drift plus covariance term sigB*theta
L = buildGen(drift + p.sigB * beta);
if nargin < 2 || isempty(meanRP)
    % Fixed point rp = CRRA*<vol^2>: scan down from high rp for sign change
    g1 = gap(RSCAN(1));
    for k = 2:numel(RSCAN)
        g0 = g1;
        g1 = gap(RSCAN(k));
        if g1 * g0 <= 0, break; end
    end
    meanRP = fzero(@gap, RSCAN([k, k-1]));
end
[Q, vol] = price(meanRP);
meanRP = p.CRRA * (phi' * vol.^2);
pOut = (0.5:N)'/N;  % Resample onto uniform probability grid
lOut = log(pOut./(1 - pOut));
value = [pOut, exp(interp1(ell, log(Q), lOut)), ...
         interp1(ell, vol, lOut, 'pchip'), ...
         stationaryDist2S(beta^2/p.reset, p.piX(2), pOut)];
if ~(isfield(p, 'quiet') && p.quiet)
    [mVol,harmQ,meanQ] = deal(vol' * phi, 1/(1./Q' * phi), Q' * phi);
    disp([1e4 * meanRP, 1e2 *mVol, 1e2 *sqrt(meanRP/p.CRRA), harmQ,meanQ]);
end

    function [Q, vol] = price(r)
    % Q and price vol at constant premium r
    Q = (spdiags(p.timePref + r - E - 0.5*p.sigB^2, 0,N,N) - L) \ones(N,1);
    vol = p.sigB + beta*gradient(log(Q), dl);
    end

    function g = gap(r)
    % CRRA*<vol^2> - r at constant premium r
    [~, v] = price(r);
    g = p.CRRA * (phi' * v.^2) - r;
    end

    function gen = buildGen(v)
    % Generator for drift v, diffusion theta^2: central differences where
    % stable, upwind elsewhere; zero-flux ends
    a = 0.5 * (beta / dl)^2;
    sup = a + max(v, 0)/dl;  
    sub = a + max(-v, 0)/dl;
    ctr = abs(v)*dl <= 0.99*beta^2;
    sup(ctr) = a + v(ctr) / (2*dl);  sup(N) = 0;
    sub(ctr) = a - v(ctr) / (2*dl);  sub(1) = 0;
    gen = spdiags([circshift(sub,-1), -(sub+sup), circshift(sup,1)], ...
                            -1:1, N, N);
    end
end