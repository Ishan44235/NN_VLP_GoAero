%% GUST .his to CSV / MAT Converter
% The .his file is self-describing. Every record starts with a 24-byte header:
%   bytes 0-1  : A4 B3 marker
%   byte  2    : record type (1 = variable declaration, 3 = data sample,
%                             6 = command event, 7 = end of file)
%   byte  3    : history stream number (histSetDt / histAddVec last arg)
%   bytes 8-15 : time (float64)
%   bytes 22-23: C2 D1 marker
% Type 1 / 6 records are followed by a 1-byte length and a name string.
% Type 3 records are followed by nVar float64 values for that stream, in the
% order the variables were declared at the top of the file.
addpath(genpath('C:\Users\ishan\Documents\NN_VLP_GoAero'));

for filenum = 32:57
HIS_FILE   = ['history' num2str(filenum) '.his'];
OUT_DIR    = 'C:\Users\ishan\Documents\NN_VLP_GoAero\LidarStateCmdPlots\';
OUTPUT_CSV = [OUT_DIR 'History' num2str(filenum) '.csv'];
OUTPUT_MAT = [OUT_DIR 'History' num2str(filenum) '.mat'];

REC_DECL = 1;  REC_DATA = 3;  REC_END = 7;
HDR      = 24;

% -------------------------------------------------------------------------
% Read raw bytes
% -------------------------------------------------------------------------
fid = fopen(HIS_FILE, 'rb');
if fid == -1, error('Cannot open %s', HIS_FILE); end
raw = fread(fid, '*uint8');
fclose(fid);
nBytes = numel(raw);
fprintf('File: %s (%.1f MB)\n', HIS_FILE, nBytes/1e6);

isRec = @(p) p + HDR - 1 <= nBytes && raw(p) == 164 && raw(p+1) == 179 ...
                                   && raw(p+22) == 194 && raw(p+23) == 209;

% -------------------------------------------------------------------------
% Pass 1: variable declarations (everything before the first data record)
% -------------------------------------------------------------------------
names  = repmat({{}}, 1, 256);          % names{stream+1} = declared variables
events = cell(0, 2);                    % {time, command} e.g. trajGo, run
pos    = 1;
while true
    if ~isRec(pos), error('Bad header record at byte %d', pos); end
    type = raw(pos+2);
    if type == REC_DATA, break; end
    L   = double(raw(pos+HDR));
    str = char(raw(pos+HDR+1 : pos+HDR+L))';
    if type == REC_DECL
        s = double(raw(pos+3));
        names{s+1}{end+1} = str;
    else
        events(end+1, :) = {typecast(raw(pos+8:pos+15), 'double'), str}; %#ok<SAGROW>
    end
    pos = pos + HDR + 1 + L;
end
nVar    = cellfun(@numel, names);
streams = find(nVar > 0) - 1;
for s = streams
    fprintf('Stream %d: %d variables (%s ... %s)\n', s, nVar(s+1), ...
            names{s+1}{1}, names{s+1}{end});
end

% -------------------------------------------------------------------------
% Pass 2: walk data records (just record positions; decoding is vectorized)
% -------------------------------------------------------------------------
maxRec  = ceil(nBytes / (HDR + 8));
recPos  = zeros(maxRec, 1);
recStrm = zeros(maxRec, 1);
nRec    = 0;
while pos + HDR - 1 <= nBytes
    if ~isRec(pos), error('Record sync lost at byte %d', pos); end
    type = raw(pos+2);
    if type == REC_DATA
        s    = double(raw(pos+3));
        next = pos + HDR + 8*nVar(s+1);
        if next - 1 > nBytes, break; end          % truncated final record
        nRec          = nRec + 1;
        recPos(nRec)  = pos;
        recStrm(nRec) = s;
        pos           = next;
    elseif type == REC_END
        break
    else                                          % command event (trajGo, ...)
        L = double(raw(pos+HDR));
        events(end+1, :) = {typecast(raw(pos+8:pos+15), 'double'), ...
                            char(raw(pos+HDR+1 : pos+HDR+L))'}; %#ok<SAGROW>
        pos = pos + HDR + 1 + L;
    end
end
recPos = recPos(1:nRec);  recStrm = recStrm(1:nRec);
for k = 1:size(events, 1)
    fprintf('Event %-10s at t = %.3f s\n', events{k,2}, events{k,1});
end

% -------------------------------------------------------------------------
% Decode each stream: record = [header | time | sentinel | values...]
% -------------------------------------------------------------------------
tS = cell(1, numel(streams));  xS = cell(1, numel(streams));
for k = 1:numel(streams)
    s        = streams(k);
    p        = recPos(recStrm == s);
    rowBytes = HDR + 8*nVar(s+1);
    idx      = p' + (0:rowBytes-1)';             % rowBytes x N byte indices
    V        = reshape(typecast(raw(idx(:)), 'double'), rowBytes/8, []).';
    tS{k}    = V(:, 2);
    xS{k}    = V(:, 4:end);
    fprintf('Stream %d: %d samples\n', s, numel(p));
end
clear idx V

% -------------------------------------------------------------------------
% Merge all streams on time (outer join; NaN where a stream has no sample)
% -------------------------------------------------------------------------
keys   = cellfun(@(t) round(t*1e6), tS, 'UniformOutput', false);
allKey = unique(vertcat(keys{:}));
nT     = numel(allKey);
allNames = [names{streams+1}];
all_data = NaN(nT, 1 + numel(allNames));
all_data(:, 1) = allKey / 1e6;
col = 2;
for k = 1:numel(streams)
    n = size(xS{k}, 2);
    [~, loc] = ismember(keys{k}, allKey);
    all_data(loc, col : col+n-1) = xS{k};
    col = col + n;
end
clear xS

bad = abs(all_data) > 1e9;  bad(:, 1) = false;
all_data(bad) = NaN;
fprintf('Time range: %.3f to %.3f s, %d rows\n', all_data(1,1), all_data(end,1), nT);

% Column names: navstate.x[0] -> navstate_x0, discGrid[3][12] -> discGrid3_12
colNames = regexprep(allNames, '\]\[', '_');
colNames = regexprep(colNames, '[\[\]]', '');
colNames = strrep(colNames, '.', '_');
colNames = ['time', colNames];

% -------------------------------------------------------------------------
% discGrid as an nT x nRows x nCols array (saved to the .mat)
% -------------------------------------------------------------------------
tok  = regexp(allNames, '^senVLPLaserOut\.discGrid\[(\d+)\]\[(\d+)\]$', 'tokens', 'once');
isG  = ~cellfun(@isempty, tok);
discGrid = [];
if any(isG)
    rc = cellfun(@(c) reshape(str2double(c), 1, 2), tok(isG), 'UniformOutput', false);
    rc = vertcat(rc{:}) + 1;                     % 1-based [row col]
    discGrid = NaN(nT, max(rc(:,1)), max(rc(:,2)));
    gCols = find(isG) + 1;                       % +1 for Time column
    for j = 1:numel(gCols)
        discGrid(:, rc(j,1), rc(j,2)) = all_data(:, gCols(j));
    end
    fprintf('discGrid: [%d x %d x %d]\n', size(discGrid));
end

% -------------------------------------------------------------------------
% Write outputs
% -------------------------------------------------------------------------
if ~exist(OUT_DIR, 'dir'), mkdir(OUT_DIR); end

% Single CSV: fixed layout LidarFileParse.py slices by position, then discGrid
%   0      time
%   1:10   navstate x0-2, v0-2, vehicleOutputs phi/theta/psi
%   10     senVLPBlock_azimuth
%   11:27  senVLPBlock_distance0..15
%   27:34  outerloop pc0-2, vc0-2, psi
%   34:    senVLPLaserOut_discGrid<row>_<col>, row-major
PY_COLS = [{'navstate_x0','navstate_x1','navstate_x2', ...
            'navstate_v0','navstate_v1','navstate_v2', ...
            'vehicleOutputs_phi','vehicleOutputs_theta','vehicleOutputs_psi', ...
            'senVLPBlock_azimuth'}, ...
           arrayfun(@(b) sprintf('senVLPBlock_distance%d', b), 0:15, 'UniformOutput', false), ...
           {'outerloop_pc0','outerloop_pc1','outerloop_pc2', ...
            'outerloop_vc0','outerloop_vc1','outerloop_vc2','outerloop_psi'}];
[found, ci] = ismember(PY_COLS, colNames);
if ~all(found)
    error('Signals missing from %s: %s', HIS_FILE, strjoin(PY_COLS(~found), ', '));
end

% discGrid columns, sorted row-major so column order is deterministic
gi = find(strncmp(colNames, 'senVLPLaserOut_discGrid', 23));
if ~isempty(gi)
    rcG = regexp(colNames(gi), 'discGrid(\d+)_(\d+)$', 'tokens', 'once');
    rcG = cellfun(@str2double, rcG, 'UniformOutput', false);
    [~, ord] = sortrows(vertcat(rcG{:}));
    gi = gi(ord);
end

outIdx = [1 ci gi];
T = array2table(all_data(:, outIdx), 'VariableNames', colNames(outIdx));
writetable(T, OUTPUT_CSV);
fprintf('Saved %d rows x %d cols to %s (%d discGrid cols)\n', ...
        nT, width(T), OUTPUT_CSV, numel(gi));

time = all_data(:, 1);
%save(OUTPUT_MAT, 'time', 'T', 'discGrid', 'events');
%fprintf('Saved time, T, discGrid, events to %s\n', OUTPUT_MAT);
end