function [value, meanRP] = value2S_FD(params)
% Equity price-payout ratio Q and risk premium for 2-state learning, solved
% for Q(p) uniform grid by Newton pseudo-transient continuation
%   input: params (struct)  sigB,reset,timePref,CRRA,X,piX,quiet
%   output: value (N x 4) [prob, Q, vol, phi] on uniform p grid
%           meanRP  mean risk premium CRRA*<vol^2>
% Summary line: [meanRP bps, mean vol %, RMS vol %, harmonic Q, mean Q]
N=10000; MAXITER=100; TOL=1E-8; INITQ=10; % low INITQ more robust than high
p = params;
beta = (p.X(2) - p.X(1)) / p.sigB;
prob = linspace(0, 1, N)';  
dp = prob(2) - prob(1);
E = p.X(1) + prob * (p.X(2) - p.X(1));
drift = p.reset * (p.piX(2) - prob); 
volP = beta * prob .* (1 - prob); 
phi = stationaryDist2S(beta^2/p.reset, p.piX(2), prob);
% Belief generator (upwind; zero-flux ends automatic since volP = 0 there)
a = 0.5 * (volP / dp).^2;
sup = a + max(drift, 0)/dp; 
sub = a + max(-drift, 0)/dp;
L0 = spdiags([circshift(sub,-1), -(sub+sup), circshift(sup,1)],-1:1,N,N);
% Centered first derivative, one-sided at ends; Bop*Q = volP.*Q'
D1 = spdiags([-ones(N,1), zeros(N,1), ones(N,1)]/(2*dp), -1:1, N, N);
D1(1, 1:2) = [-1, 1]/dp;  
D1(N, N-1:N) = [-1, 1]/dp;
sparseD = @(x) spdiags(x, 0, N, N);
Bop = sparseD(volP) * D1;
% Pricing residual and Newton-PTC solve
staticMat = L0 + p.sigB * Bop + sparseD(E + 0.5*p.sigB^2 - p.timePref);
resid = @(q) staticMat*q - p.CRRA * (p.sigB * q + Bop * q).^2 ./ q + 1;
Q = INITQ * ones(N, 1);
F = resid(Q);  
fNorm = max(abs(F) ./ Q);
dtau = 10;
for iter = 1:MAXITER
    vol = p.sigB + (Bop * Q) ./ Q;
    J = staticMat + sparseD(p.CRRA * (vol.^2 - 2 * p.sigB * vol)) ...
                  - sparseD(2 * p.CRRA * vol) * Bop;
    while true
        dQ = -(J - speye(N)/dtau) \ F;
        qTry = max(Q + dQ, 0.2*Q);
        fTry = resid(qTry);
        fNormTry = max(abs(fTry)./qTry);
        if fNormTry < 100*fNorm || dtau < 1e-3
            [Q, F, fNorm] = deal(qTry, fTry, fNormTry); break;
        end
        dtau = dtau/4;
    end
    if max(abs(dQ)./Q) < TOL && dtau > 1e5, break; end
    dtau = min(dtau*16, 1e6);
end
if iter == MAXITER, error('value2S_FD did not converge'); end
vol = p.sigB + (Bop * Q)./Q;
meanRP = p.CRRA * (phi' * vol.^2);
value = [prob, Q, vol, phi];
if ~(isfield(p, 'quiet') && p.quiet)
    [mVol,harmQ,meanQ] = deal(vol' * phi, 1/(1./Q' * phi), Q' * phi);
    disp([1e4 * meanRP, 1e2 *mVol, 1e2 *sqrt(meanRP/p.CRRA), harmQ,meanQ]);
end