function test_alignment
addpath('src/tools/matlab');
root = string(tempname);
mkdir(root);
cleanup = onCleanup(@() rmdir(root, 's'));
RecStart = 10;
save(fullfile(root,'RecStart_test.mat'), 'RecStart');
for ext = [".ns2", ".ns5"]
    fid = fopen(fullfile(root,"test"+ext),'w','l');
    fwrite(fid,'NEURALCD','char');
    fwrite(fid,[2 3],'uint8');
    fwrite(fid,380,'uint32');
    fwrite(fid,zeros(1,268),'uint8');
    fwrite(fid,[10 1 30000],'uint32');
    fwrite(fid,zeros(1,8),'uint16');
    fwrite(fid,1,'uint32');
    fwrite(fid,zeros(1,66),'uint8');
    fwrite(fid,1,'uint8');
    fwrite(fid,[0 12],'uint32');
    fwrite(fid,1:12,'int16');
    fclose(fid);
end
kdf = fullfile(root,'example.kdf');
fid = fopen(kdf,'w');
fwrite(fid,[1 0 5 0 0],'single');
fwrite(fid,[2 1 0 0 0 0 9 0 0 0 0 0],'single');
fclose(fid);
result = alignAndExportKDFNS5(root,kdf,fullfile(root,'test.ns5'),root);
assert(isequal(result.ns5_range,[2 9]));
assert(isequal(double(reshape(h5read(result.ns5_h5,'/data'),1,[])),2:9));
assert(isequal(size(h5read(result.kdf_h5,'/trainKin')),[5 2]));
disp('Synthetic MATLAB alignment passed');
end
