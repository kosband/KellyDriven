function [mdl, stats] = varianceRate(obsPay, isNoise)
% Estimate long-term variance rate varLT of log payout growth from observed 
% growth of annual payouts. Lo-MacKinlay (1988) bias-corrected variance
% rates VR(T) are corrected for sample-path wander and transitory noise by
% regressing sqrt(varLT) on level and slope of sqrt(VR(T)) for T in IXT,
% across NSIM simulated 2-state payout histories (benchmark SIGB,RESET,PLO)
% for each varLT in VARLT. Simulated histories processed like the data 
% (growth of trapezoid-averaged annual levels), with or w/o year-specific 
% level noise sized so that mean simulated VR(1) matches observed VR(1).
%   input: obsPay (nYrs x 1) observed annual log payout growth
%          isNoise [true] add year-specific transitory noise
%   output: mdl.varLT (1 x 2)  raw VR_LT (mean over IXT) and estimate
%           mdl.beta (2 x 1)  coefs on level and slope of sqrt(VR)
%           mdl.noiseSD (1 x K)  sd of year-specific level noise per varLT
%           mdl.relRMSE  relative RMS error of simulated estimates
%           mdl.medRel  median relative error of simulated estimates
%           mdl.mseTrim  share of raw MSE removed in simulations
%           stats (MAXHOLD x 2) mean and std of simulated VR/varLT by hold
MAXHOLD=50; IXT=20:50; VARLT=0.01:0.001:0.02; NSIM=4000;
if nargin < 2, isNoise = true; end
nYrs = numel(obsPay); 
Xs = (1:numel(IXT))' - (numel(IXT)+1)/2; 
Xs = Xs / (Xs' * Xs);      % OLS slope weights
lvlSlope = @(V) [mean(sqrt(V(:,IXT)), 2), sqrt(V(:,IXT))*Xs];
obsVR = vrMatrix(obsPay, MAXHOLD);
K = numel(VARLT); 
P = zeros(K * NSIM, 2); 
y = zeros(K * NSIM, 1); 
raw = y;
R = zeros(K * NSIM, MAXHOLD);
mdl.noiseSD = zeros(1, K);
for k = 1:K
    G = simGrow(VARLT(k), nYrs); 
    vr = vrMatrix(G, MAXHOLD);
    if isNoise     % year-specific level noise lifts mean VR(1) to observed
        s = sqrt(max(0, obsVR(1) - mean(vr(:,1)))/2); 
        mdl.noiseSD(k) = s;
        vr = vrMatrix(G + s * diff(randn(nYrs+1, NSIM)), MAXHOLD);
    end
    r = (k - 1) * NSIM + (1:NSIM);
    P(r,:) = lvlSlope(vr); 
    R(r,:) = vr / VARLT(k);
    y(r) = sqrt(VARLT(k));
    raw(r) = mean(vr(:,IXT), 2);
end
stats = [mean(R); std(R)]';
beta = P \ y; 
mseSqrt = mean((y - P * beta).^2);  % additive correction for squaring
est = (P * beta).^2 + mseSqrt; 
tv = y.^2;
mdl.beta = beta;
mdl.relRMSE = sqrt(mean(((est - tv)./tv).^2));
mdl.medRel = median(est ./ tv) - 1;
mdl.mseTrim = 1 - sum((tv - est).^2) / sum((tv - raw).^2);
mdl.varLT = [mean(obsVR(IXT)), (lvlSlope(obsVR) * beta)^2 + mseSqrt];

    function V = vrMatrix(Y, maxH)
    % Lo-MacKinlay variance rates of overlapping sums
    [n, nS] = size(Y); 
    C = [zeros(1, nS); cumsum(Y)]; 
    V = zeros(nS, maxH);
    for h = 1:maxH
        S = C(h+1:end,:) - C(1:end-h,:);
        V(:,h) = sum((S - mean(S)).^2)' / (h * (n - h + 1) * (1 - h/n));
    end
    end
    
    function G = simGrow(varLT, nYrs)
    % Annual log growth of trapezoid-averaged levels of 2-state payouts,
    DAYS=12; SIGB=0.06; RESET=0.96; PLO=0.082; % benchmark vals
    gap = sqrt(RESET * (varLT - SIGB^2)/2/(PLO*(1 - PLO)));   % muH - muL
    mu = gap * [PLO, PLO - 1];              % [muH muL]
    pR = 1 - exp(-RESET/DAYS); 
    lo = rand(1, NSIM) < PLO; 
    dx = zeros(DAYS * (nYrs+1), NSIM);
    for t = 1:size(dx, 1)
        rs = rand(1, NSIM) < pR; 
        lo(rs) = rand(1, nnz(rs)) < PLO;
        dx(t,:) = mu(1+lo) / DAYS + SIGB / sqrt(DAYS) * randn(1, NSIM);
    end
    % within-year cumulative growth
    cumG = cumsum(reshape(dx, DAYS, nYrs+1, NSIM));
    % trapezoid mean level / start level
    mR = (0.5 + sum(exp(cumG)) - 0.5*exp(cumG(DAYS,:,:)))/DAYS;  
    G = reshape(cumG(DAYS,1:nYrs,:) + diff(log(mR), 1, 2), nYrs, NSIM);
    end
end