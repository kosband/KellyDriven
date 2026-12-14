function [stats, mdl] = varianceRate(divGrow, days, sampleYrs, trueVR, obsPay)
% Variance rates of log payout growth by holding period across samples,
% with optional slope correction to estimate the long-term variance rate
%   input: divGrow (nObs x 1)  log payout growth, days  # obs per year
%             (days = 1: divGrow is already annual, no intra-year averaging)
%          sampleYrs  sample length in years (match observed history)
%          trueVR []  true long-term variance rate of simulated divGrow
%          obsPay []  observed annual log payout growth
%   output: stats (MAXHOLD x 6) per holding period across samples: mean,
%                 std, median, median/mean, share below mean, mean below
%                 90th percentile/mean
%           mdl (struct) slope correction fitted on holds MINYR to MAXYR
%               beta (2 x 1)  coefs on level and slope of sqrt(VR)
%               mseTrim  share of raw mean squared error removed
%               relRMSE  relative RMS error of corrected estimate
%               varLT (1 x 2)  raw and corrected varLT for obsPay
% VR = Lo-MacKinlay (1988) bias-corrected variance of overlapping sums
MAXHOLD=50; MINYR=20; MAXYR=50;
vr = vrMatrix(divGrow, days);              % nSample x MAXHOLD
mVR = mean(vr, 1);
isLo = vr < prctile(vr, 90, 1);
stats = [mVR; std(vr, 0, 1); median(vr, 1); median(vr, 1)./mVR; ...
         mean(vr < mVR, 1); sum(vr.*isLo, 1)./sum(isLo, 1)./mVR]';
if nargin < 4 || isempty(trueVR), return; end
% Regress sqrt(trueVR) on level and slope of sqrt(VR) over long holds
ixRange = MINYR:MAXYR;
Xs = (1:numel(ixRange))' - (numel(ixRange) + 1)/2;   % centered hold index
sq = sqrt(vr(:, ixRange));
pred = [mean(sq, 2), sq * Xs / (Xs' * Xs)];
beta = pred \ repmat(sqrt(trueVR), size(pred, 1), 1);
mseSqrt = mean((sqrt(trueVR) - pred*beta).^2);   % additive bias correction
resid = trueVR - ((pred * beta).^2 + mseSqrt);
rawErr = trueVR - mean(vr(:, ixRange), 2);
mdl.beta = beta;
mdl.mseTrim = 1 - (resid' * resid) / (rawErr' * rawErr);
mdl.relRMSE = sqrt(mean(resid.^2)) / trueVR;
if nargin > 4      % apply correction to observed payouts
    obsVR = mean(vrMatrix(obsPay, 1), 1);
    obsVR = obsVR(ixRange);
    sqObs = sqrt(obsVR);
    predLT = ([mean(sqObs), sqObs * Xs/(Xs'*Xs)] * beta)^2 + mseSqrt;
    mdl.varLT = [mean(obsVR), predLT];
end

    function V = vrMatrix(divGrow, days)
    % Annual growth samples (sampleYrs x nS), then VR for holds 1:MAXHOLD
    Y = double(divGrow(:));
    years = floor(numel(Y)/days);
    if days == 1
        if years > sampleYrs
            nS = floor(years/sampleYrs);
            Y = reshape(Y(1:sampleYrs*nS), sampleYrs, nS);
        end
    else   % growth of trapezoid-averaged annual levels
        cumG = cumsum(reshape(Y(1:days*years), days, years));
        mR = (0.5 + sum(exp(cumG)) - 0.5 * exp(cumG(days,:))) / days;
        G = cumG(days, 1:years-1) + diff(log(mR));
        nS = floor((years - 1) / sampleYrs);
        Y = reshape(G(1:sampleYrs*nS), sampleYrs, nS);
    end
    V = zeros(size(Y, 2), MAXHOLD);
    for hold = 1:MAXHOLD
        S = movsum(Y, [hold-1 0], 1, 'Endpoints', 'discard');
        m = hold * (sampleYrs - hold + 1) * (1 - hold/sampleYrs);  
        V(:, hold) = sum((S - mean(S)).^2, 1)' / m;
    end
    end
end