function [value, meanRP] = value3S_FD(params)
% Equity price-payout ratio Q and risk premium for 3-state learning, solved
% directly for Q on a uniform triangular grid in (P1,P2)
%   input: params (struct) sigB,reset,timePref,CRRA,X,piX,quiet
%   output: value (M x 5) [P1, P2, Q, vol, phi] at the grid nodes
%           meanRP  mean risk premium CRRA*<vol^2>
% Summary line: [meanRP bps, mean vol %, RMS vol %, harmonic Q, mean Q]
% Coarse grid solved by Newton with pseudo-transient continuation, then
% fine grid by chord Newton (Jacobian factored once), PTC as fallback
N=200; NCOARSE=50; QSEED=12; TOL=1E-6; TAU=1E4;
p = params;
[~, ~, Qcoarse, ~, ~, idc] = priceGrid(NCOARSE, QSEED);
[P1, P2, Q, vol, G] = priceGrid(N, Qcoarse, idc);
[~, anchor] = min((P1 - p.piX(1)).^2 + (P2 - p.piX(2)).^2);
G(anchor, :) = 0;  G(anchor, anchor) = 1;
phi = max(G \ double((1:size(G, 1))' == anchor), 0);
phi = phi / sum(phi);
meanRP = p.CRRA * (phi' * vol.^2);
value = [P1, P2, Q, vol, phi];
if ~(isfield(p, 'quiet') && p.quiet)
    [mVol,harmQ,meanQ] = deal(vol' * phi, 1/(1./Q' * phi), Q' * phi);
    disp([1e4 * meanRP, 1e2 *mVol, 1e2 *sqrt(meanRP/p.CRRA), harmQ,meanQ]);
end

    function [P1, P2, Q, vol, G, id] = priceGrid(N, Q, idc)
    % Generator and nonlinear pricing solution (w/o stationary calculation)
    [i, j] = ndgrid(0:N-1);
    valid = find(i + j <= N - 1);
    M = numel(valid);
    id = zeros(N, N, 'uint32');
    id(valid) = 1:M;
    P1 = i(valid) / (N - 1);
    P2 = j(valid) / (N - 1);
    isFine = ~isscalar(Q);
    if isFine
        Q = triangleInterp(P1, P2, size(idc, 1), idc) * Q;  tau = TAU;
    else
        Q = Q * ones(M, 1);  tau = 1;
    end
    E = P1 * p.X(1) + P2 * p.X(2) + (1 - P1 - P2) * p.X(3);
    Bmax = (max(p.X) - min(p.X)) / p.sigB;
    sMax = 2 / (Bmax + sqrt(Bmax^2 + 4 * p.reset));
    dt = min(1/(N-1), sMax^2);  % ensures no step outside simplex
    sqdt = sqrt(dt);
    a1dt = p.reset * (p.piX(1) - P1) * dt;
    a2dt = p.reset * (p.piX(2) - P2) * dt;
    b1s = P1 .* (p.X(1) - E) / p.sigB * sqdt;
    b2s = P2 .* (p.X(2) - E) / p.sigB * sqdt;
    Tp = triangleInterp(P1 + a1dt + b1s, P2 + a2dt + b2s, N, id);
    Tm = triangleInterp(P1 + a1dt - b1s, P2 + a2dt - b2s, N, id);
    R = (Tp + Tm) / 2;
    B = (Tp - Tm) / (2 * sqdt);
    I = speye(M);
    sparseD = @(x) spdiags(x, 0, M, M);
    A = (R - I) / dt + (1 - 2 * p.CRRA) * p.sigB * B ...
            + sparseD(E + (0.5 - p.CRRA) * p.sigB^2 - p.timePref);
    residual = @(q) A * q - p.CRRA * (B * q).^2 ./ q + 1;
    jacFun = @(y) A + sparseD(p.CRRA * y.^2) - sparseD(2 * p.CRRA * y) * B;
    F = residual(Q);
    err = max(abs(F) ./ Q);
    needFac = true;
    for iter = 1:100
        if err < TOL, break; end
        if needFac
            dJ = decomposition(jacFun((B * Q) ./ Q) - I / tau, 'lu');
            needFac = ~isFine;
        end
        dQ = -(dJ \ F);
        accepted = false;
        for k = 0:13
            qTry = max(Q + 2^-k * dQ, 0.2 * Q);
            fTry = residual(qTry);
            eTry = max(abs(fTry) ./ qTry);
            if eTry < err
                if isFine && (k > 0 || eTry > 0.7*err), needFac = true; end
                [Q,F,err,tau] = deal(qTry, fTry, eTry, min(16*tau, TAU));
                accepted = true;
                break;
            end
        end
        if ~accepted, tau = min(tau / 4, 200); needFac = true; end
    end
    if err >= TOL, error('Pricing did not converge'); end
    vol = p.sigB + (B * Q) ./ Q;
    G = (R' - I) / dt;
    end

    function T = triangleInterp(x, y, N, id)
    % Barycentric interpolation on the triangular grid
    x = max(x(:), 0);  y = max(y(:), 0);
    t = max(1, x + y);
    u = (N - 1) * (x ./ t);  v = (N - 1) * (y ./ t);
    i = min(floor(u), N - 2);  f = u - i;
    j = min(floor(v), N - 2);  g = v - j;
    d = 1 - f - g;  
    upper = d < 0;
    base = i + 1 + N * j;
    C = [id(base + (N + 1) * upper), id(base + 1), id(base + N)];
    W = [abs(d), f + upper .* d, g + upper .* d];
    C(C == 0) = 1;  % Zero-weight vertices on the simplex edge
    m = numel(x);
    T = sparse(repmat((1:m)', 3, 1), double(C(:)), W(:), m, nnz(id));
    end
end