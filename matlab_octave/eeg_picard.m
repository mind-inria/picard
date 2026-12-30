function EEG = eeg_picard(EEG, varargin)
% Runs Picard on an EEGLAB dataset with picard_python_port, and fills in
% icaweights, icasphere, icawinv, icachansind and icaact.
%
% Usage:
%   EEG = eeg_picard(EEG)
%   EEG = eeg_picard(EEG, 'mode', 'ortho', 'pca', 20)
%
% Options (names are not case-sensitive):
%   'mode'    - 'standard' (default) or 'ortho' (Picard-O), same as 'ortho' false/true
%   'pca'     - number of components, same as 'n_components' (default: all)
%   'maxiter' - maximal number of iterations, same as 'max_iter' (default: 512)
%   'ortho', 'extended', 'n_components', 'w_init', 'max_iter', 'tol', 'm',
%   'lambda_min', 'ls_tries', 'centering', 'verbose' - see picard_python_port
%
% Accepted for compatibility, without effect: 'python_defaults' true,
% 'whiten' true, 'distribution' 'logcosh', 'renormalization' 'pythonlike'.
% Other distributions and renormalizations are ignored with a warning;
% 'python_defaults' false and 'whiten' false are errors. Use picard.m for these.

if mod(length(varargin), 2) == 1
    error('There should be an even number of optional parameters');
end

options = {};
for i = 1:2:length(varargin)
    param = lower(varargin{i});
    value = varargin{i + 1};
    switch param
        case 'mode'
            if ~any(strcmp(value, {'standard', 'ortho'}))
                error('Wrong ICA mode: ''mode'' must be ''standard'' or ''ortho''');
            end
            options = [options, {'ortho', strcmp(value, 'ortho')}];
        case 'pca'
            options = [options, {'n_components', value}];
        case 'maxiter'
            options = [options, {'max_iter', value}];
        case {'ortho', 'extended', 'n_components', 'w_init', 'max_iter', 'tol', ...
              'm', 'lambda_min', 'ls_tries', 'centering', 'verbose'}
            options = [options, {param, value}];
        case {'python_defaults', 'whiten'}
            if ~value
                error('eeg_picard does not support ''%s'' false: use picard.m', param);
            end
        case 'distribution'
            warn_if_ignored(param, value, 'logcosh');
        case 'renormalization'
            warn_if_ignored(param, value, 'pythonlike');
        otherwise
            error('Parameter ''%s'' unknown', param);
    end
end

[K, W, ~] = picard_python_port(double(EEG.data), 'verbose', true, options{:});
EEG.icaweights = W * K;
EEG.icasphere = eye(size(EEG.icaweights, 2));
EEG.icawinv = pinv(EEG.icaweights);
EEG.icachansind = 1:size(EEG.icaweights, 2);
EEG.icaact = EEG.icaweights * EEG.icasphere * EEG.data(EEG.icachansind, :);
EEG.icaact = reshape(EEG.icaact, size(EEG.icaweights, 1), EEG.pnts, EEG.trials);
end

function warn_if_ignored(param, value, used)
    if ~strcmp(value, used)
        warning('eeg_picard ignores ''%s'' and uses ''%s'': for other values, use picard.m', param, used);
    end
end
