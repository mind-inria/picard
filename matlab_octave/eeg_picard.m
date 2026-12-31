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
%   'pca'     - number of components, same as 'n_components' (default or 0: all)
%   'maxiter' - maximal number of iterations, same as 'max_iter' (default: 512)
%   'w_init'  - 'identity' (default), 'random' (the start used by the PICARD 2.0
%               plugin) or a matrix
%   'ortho', 'extended', 'n_components', 'max_iter', 'tol', 'm', 'lambda_min',
%   'ls_tries', 'centering', 'verbose' - see picard_python_port
%   Except for 'mode', [] gives the default value of these options.
%
% For compatibility with the PICARD 2.0 plugin:
%   'python_defaults' false or 'whiten' false - runs picard.m as this plugin did,
%   with the options of picard.m only ('w_init' must be a matrix). As in this
%   plugin, 'maxiter', 'tol', 'm', 'centering', 'distribution' and
%   'renormalization' then have an effect only with 'python_defaults' false.
%   'python_defaults' true, 'whiten' true, 'distribution' 'logcosh' and
%   'renormalization' 'pythonlike' - no effect. Otherwise, other distributions and
%   renormalizations are ignored with a warning: use picard.m for these.

if mod(length(varargin), 2) == 1
    error('There should be an even number of optional parameters');
end

if any_false(varargin, {'python_defaults', 'whiten'})
    % picard_python_port cannot do this: same call as in the PICARD 2.0 plugin
    options = picard_options(varargin, size(EEG.data, 1));
    [~, EEG.icaweights] = picard(double(EEG.data), 'python_defaults', true, 'verbose', true, 'mode', 'standard', options{:});
else
    options = port_options(varargin, size(EEG.data, 1));
    [K, W, ~] = picard_python_port(double(EEG.data), 'verbose', true, options{:});
    EEG.icaweights = W * K;
end
EEG.icasphere = eye(size(EEG.icaweights, 2));
EEG.icawinv = pinv(EEG.icaweights);
EEG.icachansind = 1:size(EEG.icaweights, 2);
EEG.icaact = EEG.icaweights * EEG.icasphere * EEG.data(EEG.icachansind, :);
EEG.icaact = reshape(EEG.icaact, size(EEG.icaweights, 1), EEG.pnts, EEG.trials);
end

function res = any_false(args, names)
    % true if one of these options is false
    res = false;
    for i = 1:2:length(args)
        res = res || (any(strcmpi(args{i}, names)) && isequal(args{i + 1}, false));
    end
end

function options = picard_options(args, n_channels)
    % same options, checked, and without 'pca' for all components
    options = {};
    for i = 1:2:length(args)
        value = args{i + 1};
        if strcmpi(args{i}, 'pca')
            value = check_components(value, n_channels);
            if isempty(value), continue, end
        elseif strcmpi(args{i}, 'w_init') && ~isnumeric(value)
            error('''w_init'' must be a matrix with ''python_defaults'' or ''whiten'' false');
        end
        options = [options, {args{i}, value}];
    end
end

function value = check_components(value, n_channels)
    if isequal(value, 0), value = []; end  % all components
    if any(value < 1 | value > n_channels)
        error('The number of components must be between 1 and the number of channels');
    end
end

function options = port_options(args, n_channels)
    % options of picard.m -> options of picard_python_port
    options = {};
    for i = 1:2:length(args)
        param = lower(args{i});
        value = args{i + 1};
        % names of picard.m that picard_python_port calls differently
        switch param
            case 'mode'
                if ~any(strcmp(value, {'standard', 'ortho'}))
                    error('Wrong ICA mode: ''mode'' must be ''standard'' or ''ortho''');
                end
                param = 'ortho';
                value = strcmp(value, 'ortho');
            case 'pca'
                param = 'n_components';
            case 'maxiter'
                param = 'max_iter';
        end
        switch param
            case {'ortho', 'extended', 'n_components', 'w_init', 'max_iter', 'tol', ...
                  'm', 'lambda_min', 'ls_tries', 'centering', 'verbose'}
                if strcmp(param, 'n_components')
                    value = check_components(value, n_channels);
                end
                if ~isempty(value)
                    options = [options, {param, value}];
                end
            case {'python_defaults', 'whiten'}
                if ~isequal(value, true)
                    error('''%s'' must be true or false', param);
                end
            case 'distribution'
                warn_if_ignored(param, value, 'logcosh');
            case 'renormalization'
                warn_if_ignored(param, value, 'pythonlike');
            otherwise
                error('Parameter ''%s'' unknown', param);
        end
    end
end

function warn_if_ignored(param, value, used)
    if ~strcmp(value, used)
        warning('eeg_picard ignores ''%s'' and uses ''%s'': for other values, use picard.m', param, used);
    end
end
