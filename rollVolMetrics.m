function stats = rollVolMetrics(ret, isSP, years)
% Metrics of rolling monthly (21-day) realized vol rv, as in Table 2
%   input: ret (N x 1) daily log returns,  isSP [false]  if true, annualize
%          S&P data by 252 trading days a year rather than model's 250
%          years [98]  length of subsamples for sdStats
%   output: stats (1[2] x 5) [5th pctile rv, monthly autocorr of log rv, 
%                            median rv, share of rv<10%, 99.5th pctile rv]
%              row 2 is std(row 1) of samples lasting years if >1 sample
MONTH=21; DAYS=[250 252]; YEARS=98;
if nargin < 3, years = YEARS; end
if nargin < 2, isSP = false; end
daysInYr = DAYS(isSP + 1); 
rv = sqrt(daysInYr * movmean(double(ret).^2, MONTH));
try  % corr() needs Statistics Toolbox so test it
    autocor = @(v) corr(v(1:end-MONTH), v(MONTH+1:end));
    autocor(randn(3*MONTH,1));   % corr() needs Statistics Toolbox
catch  % else use 2nd element of corrcoef()
    r12 = @(c) c(2);   % alternative work w/o Statistics Tollbox
    autocor = @(v) r12(corrcoef(v(1:end-MONTH), v(MONTH+1:end))); 
end
metrics = @(v) [prctile(v,5), autocor(log(v)), median(v), ...
                   mean(v < 0.1), prctile(v,99.5)];
stats = metrics(rv);
nHist = round(daysInYr * years);  
nSample = floor(numel(rv) / nHist);
if nSample < 2, return; end
rvs = reshape(rv(1:nHist*nSample), nHist, nSample);
stats(2,:) = std(cell2mat(arrayfun(@(i) metrics(rvs(:,i)), (1:nSample)',...
                      'UniformOutput', false)));