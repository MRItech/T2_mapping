% Demo T2 mapping using exponential fitting vs Bloch modeling
% % Univ. of Alberta, 2026
% Author: N Naji, nashwana@ualberta.ca
 
clear

addpath('src');
 %% settings
core_no = 20;
dir_name = 'Vendor_1';
sufx = 'sample_LUT';

B1_range = .3:.01:1.5; % 
T2_range = [5:0.5:200];  % in ms
T1_range = 1000; % ms

TR = 2000; % ms
ref_FA = [160 160]; % refocusing flip angles
ETL = 16;% train length

% load seq diagram
load('sample_data\plsq_TSE.mat')  
param.echonum = [1, 8]; % selected echoes 

% show sequence
figure, ax1 = subplot(4,1,1); plot(wf.t*1e3, abs(wf.norm_rf)), ylabel ('RF abs'), xlim([wf.t(1) wf.t(end)]*1e3)
ax2 =subplot(4,1,2); plot(wf.t*1e3, angle(wf.norm_rf)), ylabel ('RF phase'), xlim([wf.t(1) wf.t(end)]*1e3)
ax3 =subplot(4,1,3); plot(wf.t*1e3, wf.gss), ylabel ('Slice Selection'), xlim([wf.t(1) wf.t(end)]*1e3)
ax4 =subplot(4,1,4); plot(wf.t*1e3, wf.ro), ylabel ('Readout'), xlim([wf.t(1) wf.t(end)]*1e3)
 linkaxes([ax1 ax2 ax3 ax4],'x');
%% sequence parameter
param.ref_FA = ref_FA; % deg
param.ETL = ETL; %param.echo2indx = echo2indx;

param.CF =  127685360; % Hz;
param.T1_range = T1_range/1000;

param.gamma_Hz = 42576000; %42.58*1e6;

param.B0 = param.CF/param.gamma_Hz;

param.TR = TR/1000; % in sec
param.thickness = 3 ; %mm

param.ex_FA = 90; % deg

param.ex_init_phase = 90; % deg
param.ref_init_phase = 0; % deg

param.no_core = core_no;


% range T2 B1
param.T2_range = T2_range/1000; % sec
param.T2_size = numel(T2_range);
param.B1_size = numel(B1_range);
param.B1_range  = B1_range;
param.str_pos_z = param.thickness*1.5 * 1e-3;


 %% compute and store lookup table
if ~exist(dir_name,'dir')
    mkdir(dir_name)
end

table_name = [dir_name,'/',sufx,'_lookupTable_T2_',num2str(T2_range(1)),'_',num2str(T2_range(end)),'_pulseq.mat'];

% parallel cpu processing
p = gcp;
if isempty(p)
    p =parpool(core_no);
end
% run
t= tic;
fun_comp_LUT(table_name, param, wf,para);
toc(t)


%% simulate dual echo FSE

% load lookup table
tbl = load(table_name);
lookupTable_ = single(abs(tbl.Sx + 1j*tbl.Sy));
% re-arrange dimensions such as [T2, B1, echoes]
lookupTable_ = permute(lookupTable_,[2 1 3]);
TEs = 12*1e-3*(1:size(lookupTable_,3));
T2_range = single(tbl.param.T2_range);
B1_range = single(tbl.param.B1_range);
% example signal decay for T2 = 60 ms
figure, plot(TEs*1e3, squeeze(lookupTable_(111, 60, :)./lookupTable_(111, 60, 1))), title('S(t) for T2 = 60 ms')
ylabel('Normalized S(t)'), xlabel('TE (ms)'), grid on

% interpolate to 0.1 ms
[T2_range_org, B1_range_org] = ndgrid(T2_range,B1_range );

T2_range_fine = [T2_range(1)*1000:0.1:T2_range(end)*1000]/1000;
[T2_range_intrp, B1_range_org_] = ndgrid(T2_range_fine, B1_range);
lookupTable_intrp = single(interpn(T2_range_org,B1_range_org, lookupTable_, T2_range_intrp, B1_range_org_, 'linear'));

% load phantom (ground truth) 
phntm = load("sample_data\T2_phantom.mat");
N = size(phntm.T2_groundtruth);
mask = phntm.T2_groundtruth>0;

% find corresponding signals from LUT
[~, tIdx] = ismember(round(phntm.T2_groundtruth*1e4), round(T2_range_fine*1e4));
tIdx(tIdx==0) = length(T2_range_fine);

[~, bIdx] = ismember(round(phntm.B1_map*100), round(B1_range*100));
bIdx(bIdx==0) = 1;


FSE = zeros([N 2]); 

% form simlated FSE (2 echoes)
[nx, ny, nz] = size(lookupTable_intrp);
out_size = size(tIdx);
lin_idx = sub2ind([nx, ny], tIdx(:), bIdx(:));
S_flat = reshape(lookupTable_intrp, nx * ny, nz);

FSE(:,:,:,1) =  1e3*reshape(S_flat(lin_idx, tbl.param.echonum(1)), out_size).*mask;
FSE(:,:,:,2) =  1e3*reshape(S_flat(lin_idx, tbl.param.echonum(2)), out_size).*mask;

% optional: add noise
sigma = 0.00 * max(FSE(:));    % Noise standard deviation 
FSE_noisy = sqrt((FSE + sigma*randn([N 2])).^2 + (sigma.*randn([N 2])).^2);

%% fit using exponential fit and using Lookup table


% 1) exponential fit apporach
opt.useGPU = 0;
opt.use_mask = 0; 
opt.field_correct = 0;
opt.gauss_smoth =0;
opt.truncate_threshold =0;
opt.refine_nl = 0;
opt.verbose = 0;

% prep magnitude, TEs_sec, voxel_size_mm, SliceThickness_mm
Raw.mag = FSE_noisy;
Raw.ph = zeros(size(Raw.mag)); % no phase images
Raw.vox = phntm.vox;
Raw.SliceThickness = Raw.vox(3);
Raw.TE = TEs(tbl.param.echonum);


 % run fitting
 disp('-- Exponential Fitting ...')
[R2, S0, residual] = f_R2s_mapping(Raw, opt,mask);

 T2map_exp = 1./R2;
 T2map_exp (isnan(T2map_exp)) = 0;
 T2map_exp(isinf(T2map_exp))=0;




% 2) lookup table approach

% normalize FSE and lookupTable by first echo
FSE_n = FSE_noisy(:,:,:,2)./FSE_noisy(:,:,:,1);
lookupTable =  (lookupTable_intrp(:,:,tbl.param.echonum(2)) ./ lookupTable_intrp(:,:,tbl.param.echonum(1)));
% B1map
B1map = phntm.B1_map;
% run fit
 t= tic;
 disp('-- Bloch-based Fitting ...')
 [T2map_LUT,B1map ]= T2map_from_lookupTable_par( lookupTable, FSE_n, T2_range_fine, B1map, B1_range );
 
 toc(t)

 %% compare results
 slc = 110;
 figure
 subplot(2,3,1), imagesc(phntm.T2_groundtruth(:,:,slc)*1e3, [0 150]), title('T2 (groundtruth)'), colorbar
 subplot(2,3,2), imagesc(T2map_exp(:,:,slc).*mask(:,:,slc)*1e3, [0 150]), title('T2 (Exponential Fit)'), colorbar
 subplot(2,3,3), imagesc(T2map_LUT(:,:,slc).*mask(:,:,slc)*1e3, [0 150]), title('T2 (Bloch Fit)'), colorbar

 diff_exp = abs(T2map_exp - phntm.T2_groundtruth)./phntm.T2_groundtruth*100;
 diff_bloch = abs(T2map_LUT - phntm.T2_groundtruth)./phntm.T2_groundtruth*100;

 subplot(2,3,4), imagesc(phntm.B1_map(:,:,slc)*1e2, [50 150]), title('B1 map'), colorbar
 subplot(2,3,5), imagesc((diff_exp(:,:,slc)).*mask(:,:,slc), [0 60]), title('% Error (Exponential Fit)'), colormap("jet"),colorbar
 subplot(2,3,6), imagesc(diff_bloch(:,:,slc).*mask(:,:,slc), [0 60]), title('% Error (Bloch Fit)'), colormap("jet"), colorbar