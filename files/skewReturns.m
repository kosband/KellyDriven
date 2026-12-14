function stats = skewReturns(ret, days, sampleYrs)
% Skewness of annual log returns across samples of sampleYrs years
%   input: ret  daily log returns, days  # obs per year
%          sampleYrs  sample length in years (match empirical history)
%          for monthly returns pass days = 21 and sampleYrs in months
%   output: stats (1 x 2) mean and std dev of sample skewness
%           (std = 0 for a single sample)
years = floor(numel(ret)/days);
retYr = sum(reshape(double(ret(1:days*years)), days, years));
nSample = max(floor(years/sampleYrs), 1);
Y = reshape(retYr(1:min(sampleYrs*nSample, years)), [], nSample);
Ydev = Y - mean(Y);
s = mean(Ydev.^3) ./ mean(Ydev.^2).^1.5;  % = skewness(Y)
stats = [mean(s), std(s)];