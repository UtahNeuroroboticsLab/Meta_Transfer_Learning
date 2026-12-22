function NIPOffset = CalculateNIPOffset(NS2File, RecStartFile);
% caluculates NIP offset for corrupted nsx data taken after 5/19/2016
% works on data recorded using FeedbackDecode
% inputs: NS2 (full file path string, *.ns2), RecStart.mat or
% SSStruct.mat (fullfile path string)
% outputs: NIPOffset : offset in NIP samples.  This number is the number of NIP samples the NSx files are leading the KDF
% file
sync = load(RecStartFile);
hdr = fastNSxRead('File', NS2File);
if isfield(sync, 'RecStart')
    start = sync.RecStart;
elseif isfield(sync, 'SS') && isfield(sync.SS, 'RecStart')
    start = sync.SS.RecStart;
else
    error('Alignment:MissingOffset', 'No RecStart in synchronization file.');
end
validateattributes(start, {'numeric'}, {'scalar','finite'});
NIPOffset = double(start) - double(hdr.NIPStart);
end
