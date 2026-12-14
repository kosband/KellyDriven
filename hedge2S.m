function [value, meanRP, CRRA] = hedge2S(params, meanRP)
% Equity price-payout ratio Q for 2-state learning, priced by CRRA investor
% with Merton hedging. Same grid, generator, outputs as value2S_FD_constRP
%   rp = CRRA*vol^2 - vol*beta*g'/g, where g is the positive principal
%   eigenfunction of  (beta^2/2) g'' + drift g' + CRRA(1-CRRA)/2 vol^2 g = kappa g
%   (long-horizon CRRA utility of terminal wealth, fixed r, equity share 1),
%   and Q solves  (timePref + rp - E - sigB^2/2) Q = 1 + (drift + sigB*beta) Q' + (beta^2/2) Q''
% with derivatives in log-odds ell = log(p/(1-p)).
%   input: params (struct)  sigB,reset,timePref,CRRA,X,piX,quiet   
%          meanRP  target mean premium; if given, CRRA adjusted to hit it,
%                   otherwise p.CRRA is used
%   output: value   (N x 6) [prob, Q, vol, phi, rp,hedge] on uniform p grid
%           meanRP  mean premium <rp>, CRRA  risk aversion used
% Summary line: [meanRP bps,RMS vol %,harmonic Q,mean Q,CRRA,mean hedge bps]
N=3000; LOGMAX=12; TOL=1E-10;
p = params;
beta = (p.X(2) - p.X(1)) / p.sigB;
ell = linspace(-LOGMAX, LOGMAX, N)';  
dl = ell(2) - ell(1);
prob = 1 ./ (1 + exp(-ell));
E = p.X(1) + prob * (p.X(2) - p.X(1));
% Drift of log-odds (Ito): reset term + Bayesian curvature term
drift = p.reset * (p.piX(2) - prob) ./ (prob .* (1 - prob)) ...
                + 0.5 * beta^2 * (2 * prob - 1);
L0 = buildGen(drift);   % belief generator, for the hedging eigenfunction
phi = stationaryDist2S(beta^2/p.reset, p.piX(2), prob);
% Pricing generator: belief drift plus covariance term sigB*beta
L = buildGen(drift + p.sigB * beta);
% Equilibrium state (shared with nested functions; each solve warm-starts)
[rp, Q, vol, hedge] = deal(0.05 * ones(N,1), [], [], []);
if nargin < 2 || isempty(meanRP)
    CRRA = p.CRRA;
    meanRP = equilibrium(CRRA);
else
    % Secant on CRRA to match the target mean premium
    c0 = p.CRRA;    gap0 = equilibrium(c0) - meanRP;
    c1 = 1.1 * c0;  gap1 = equilibrium(c1) - meanRP;
    for j = 1:20
        c2 = c1 - gap1 * (c1 - c0) / (gap1 - gap0);
        c0 = c1;  gap0 = gap1; c1 = c2;
        gap1 = equilibrium(c1) - meanRP;
        if abs(gap1) < TOL, break; end
    end
    CRRA = c1;
end
if ~(isfield(p, 'quiet') && p.quiet)
    disp([1e4*meanRP, 1e2*sqrt(phi'*vol.^2), 1/(phi'*(1./Q)), phi'*Q, ...
          CRRA, 1e4*(phi'*hedge)]);
end
% Resample onto uniform probability grid (as in value2S_FD_LCH)
pOut = (0.5:N)' / N;
lOut = log(pOut ./ (1 - pOut));
value = [pOut, exp(interp1(ell, log(Q), lOut)), ...
         interp1(ell, vol, lOut, 'pchip'), ...
         stationaryDist2S(beta^2 / p.reset, p.piX(2), pOut), ...
         interp1(ell, [rp, hedge], lOut, 'pchip')];

    function mRP = equilibrium(gam)
    % fixed point rp = gam*vol^2 + hedge, starting from current rp
    for iter = 1:1000
        Q = (spdiags(p.timePref+rp-E-0.5*p.sigB^2,0,N,N) - L) \ ones(N,1);
        vol = p.sigB + beta * gradient(log(Q), dl);
        V = 0.5 * gam * (1 - gam) * vol.^2;
        % identify eigenvector by outputting [g,~] not g
        [g, ~] = eigs(L0 + spdiags(V, 0, N, N), 1, max(V) + 0.5); 
        hedge = -beta * vol .* gradient(g, dl) ./ g;
        rpNew = gam * vol.^2 + hedge;
        if max(abs(rpNew - rp)) < TOL, break; end
        rp = rpNew;
    end
    mRP = phi' * rp;
    end

    function gen = buildGen(v)
    % Generator for drift v, diffusion beta^2: central differences where
    % stable, upwind elsewhere; zero-flux ends
    a = 0.5 * (beta/dl)^2;
    sup = a + max(v, 0) / dl;  
    sub = a + max(-v, 0) / dl;
    ctr = abs(v)*dl <= 0.99 * beta^2;
    sup(ctr) = a + v(ctr) / (2*dl); sup(N) = 0;  
    sub(ctr) = a - v(ctr) / (2*dl); sub(1) = 0;
    gen = spdiags([circshift(sub,-1), -(sub + sup), circshift(sup,1)], ...
                        -1:1, N, N);
    end
end