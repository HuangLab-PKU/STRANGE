% STRANGE_FFT.m
% =========================================================================
% STRANGE Single-Ion Super-Resolution Preprocessing & Sliding-Window FFT Deconvolution Script
%
% Prerequisites:
%   1. All .m scripts and compiled binaries (read_mzml_mex.mexw64, Deconv_iso.exe, and runtime DLLs)
%      reside together in the 'bin' folder. Set 'bin' as the MATLAB Current Folder and run directly from there.
%   2. Execute this script section-by-section (separated by %%, via "Run Section" / Ctrl+Enter)
%      after entering parameters in each section.
%   3. IMPORTANT: If proceeding to STRANGE_MLR_calc.m afterwards, do NOT clear workspace variables.
% =========================================================================

clear
% [Section 1] Import centroided mzML file and perform single-ion preprocessing (Typical runtime: 2–5 min)
% Calls CDMS_pre_process (in CDMS_pre_process.m), which invokes read_mzml_mex.mexw64 to read and preprocess the mzML file.
% Enter file path, m/z bounds, IT-normalized intensity bounds, FWHM-fold criterion for signal filtering, and MS resolving power.

file_path = '..\demo_data\AGP+5warfarin.mzML';    % Path to centroided 64-bit mzML file converted via MSConvert (Peak Picking enabled; Vendor or other algorithms)
mz_min=3000;                % Lower m/z bound (in Th); also serves as the zero-offset reference for relative m/z coordinates in MLR scripts
mz_max=4500;                % Upper m/z bound (in Th)
int_min=40;                 % Lower threshold for injection-time (IT)-normalized single-ion signal intensity
int_max=300;                % Upper threshold for IT-normalized single-ion signal intensity
times_FWHM=2;               % FWHM-fold criterion for signal filtering (default: 2; removes intra-scan peak pairs separated by < 2*FWHM arising from ions that fragmented/decayed during the transient)
MSresolution=200000;        % Nominal Orbitrap resolving power setting at m/z 400 during acquisition (e.g., 200000 or 800000)

data0 = CDMS_pre_process(file_path,int_min,MSresolution,times_FWHM);

%%
% [Section 2] Construct and plot the 3D I–z–m/z map (3D I-z-m/z CDMS-map) (Typical runtime: < 1 min)
% Enter linear single-ion signal intensity-to-charge calibration coefficients.
% Note: cal_k and cal_b ONLY scale the vertical axis of the CDMS plots and have NO effect on STRANGE (FFT or MLR) results;
%       you may even set cal_k = 1 and cal_b = 0 to inspect raw IT-normalized signal intensity directly for ROI drawing.

cal_b=21.742;               % Intercept of linear CDMS calibration: intensity = z * cal_k - cal_b (set to 0 to view raw intensity)
cal_k=10.596;               % Slope of linear CDMS calibration (calibrated on the UHMR used here; set to 1 to view raw intensity)
% cal_b=0;
% cal_k=1;

data=data0;

% RT1=0;
% RT2=100;
% data=data((data(:,3)>RT1)&(data(:,3)<RT2),:);

data=data(mz_min<data(:,1),:); 
data=data(data(:,1)<mz_max,:);
data=data(int_min<data(:,2),:);
data=data(data(:,2)<int_max,:);
figure()
histogram2(data(:,1),(data(:,2)+cal_b)/cal_k,1000,'DisplayStyle','tile','ShowEmptyBins','off')
colormap("jet")
colorbar
g=gca;
g.XLim=[mz_min,mz_max];

g.ColorScale='log';
g.CLim(1)=1;

%%
% [Section 3] Define Region of Interest (ROI) and build the super-resolution I-m/z histogram (Typical runtime: 1–2 min)
% Instructions for interactive ROI selection:
%   1. Click the 3D I-z-m/z CDMS-map figure window from Section 2 to make it active, then run this section;
%   2. Left-click sequentially on the 3D plot to add polygon vertices, and right-click (or double-click) to finish drawing;
%   3. CRITICAL CONSTRAINT: At any given m/z, ensure the upper-to-lower true charge span within the ROI is < 2-fold (z_max / z_min < 2)
%      so that higher-order FFT harmonics do not overlap with genuine higher-charge ions and can be directly discarded;
%   4. Save the 'roi' variable to a .mat file for reuse; when reusing a loaded 'roi', comment out 'roi=drawpolygon;' below.

roi=drawpolygon;            % Interactive polygon ROI drawing; comment out this line when reusing a pre-loaded 'roi' variable
resolution=2000;            % Histogram binning density: number of bins per 1 m/z unit (default: 2000, i.e., 0.0005 m/z bin width; rarely modified)

data2=data(inROI(roi,data(:,1),(data(:,2)+cal_b)/cal_k),:);
mz=[];
[count,edges] = histcounts(data2(:,1),(mz_max-mz_min)*resolution,'BinLimits',[mz_min,mz_max]);
mz(2,:)=count;
mz(1,:)=(edges(1:size(edges,2)-1)+edges(2:size(edges,2)))/2;
fig=figure();
plot(mz(1,:),mz(2,:))


%%
% [Section 4] (Optional) Plot conventional CDMS mass distribution curve (Typical runtime: < 1 min)
% Specify the upper mass limit (in Da) and histogram mass bin width (in Da) below

mass_CDMS_bin=100;          % CDMS histogram mass bin width
mass_CDMS_max=1000*60;    % CDMS upper mass limit

figure
[count_mass,edges_mass] = histcounts(data2(:,1).*(data2(:,2)+cal_b)/cal_k,0:mass_CDMS_bin:mass_CDMS_max);
plot((edges_mass(1:size(edges_mass,2)-1)+edges_mass(2:size(edges_mass,2)))/2,count_mass./max(count_mass))

%%
% [Section 5] Perform STRANGE sliding-window FFT deconvolution and plot 3D I-z-m/z SR-map (Typical runtime: < 1 min)
% Configure FFT window width, sliding step size, and maximum evaluated charge state.
% Tuning notes: FFT mass resolution follows Rm,FFT ≈ STFT_dmz * z (Da).
%   - Choose STFT_dmz between 1 and 16 m/z according to SNR (do NOT use >= 32 m/z).
%   - Recommended STFT_step: <= STFT_dmz (e.g., 0.1 or 1 m/z when STFT_dmz = 1; 1 m/z when STFT_dmz = 4–16).

STFT_dmz=1;                 % FFT window width w in m/z (Th); select 1–16 according to SNR (avoid >= 32)
STFT_step=0.1;              % Sliding-window step size in m/z (Th); recommended <= STFT_dmz
charge_max_fft=60;          % Upper bound of evaluated charge states in FFT frequency space (evaluates z = 1 to charge_max_fft)

res=[];
j=1;
for i=mz_min:STFT_step:mz_max-STFT_dmz
    f0=abs(fft(mz(2,(i-mz_min)*resolution+1:(i-mz_min+STFT_dmz)*resolution))/(STFT_dmz*resolution));
    res(:,j)=f0(2:STFT_dmz*charge_max_fft+1);
    j=j+1;
end
fig=figure();
imagesc([mz_min+STFT_dmz/2,mz_max-STFT_dmz/2],[1/STFT_dmz,charge_max_fft],res)
axis xy
colormap("jet")
colorbar
g=gca;
g.ColorScale='log';
g.CLim(1)=0.001;

%%
% [Section 6] (Optional) Plot charge-specific mass distributions for individual charge states (Typical runtime: < 1 min)
% Enter the genuine fundamental integer charge-state range to plot (discarding 2x/3x harmonic bands)

charge_min=8;               % Minimum fundamental integer charge state
charge_max=12;              % Maximum fundamental integer charge state

charge_range=charge_min:charge_max;
figure()
hold on
for i=charge_range
    plot((((1:size(res,2))-1)*STFT_step+mz_min+STFT_dmz/2)*i-i,res(i*STFT_dmz,:))%./max(res(i*STFT_dmz,:)))
end
legend1=[];
j=1;
for i=charge_range
    legend1{j}=num2str(i)+"+";
    j=j+1;
end
legend(legend1)

%%
% [Section 7] (Optional) Compute and plot the summed ensemble mass distribution across charge states (Typical runtime: < 1 min)
% Enter the target mass range (in Da)

mass_min=35000;             % Lower mass bound in Da
mass_max=40000;             % Upper mass bound in Da

mass=zeros(1,mass_max-mass_min+1);
for i=charge_range
    mass=mass+interp1((((1:size(res,2))-1)*STFT_step+mz_min+STFT_dmz/2)*i-i,res(i*STFT_dmz,:),mass_min:mass_max,'linear',0);
end
figure()
plot(mass_min:mass_max,mass)%./max(mass))

%%
% [Section 8] (Optional) Decompose the full super-resolution m/z spectrum into charge-specific sub-spectra by FFT proportions (Typical runtime: < 1 min)

res_mz=STFT_step/2.355;
pdf0 = makedist('Normal','mu',0,'sigma',res_mz);
pdf1=pdf(pdf0,(-res_mz*10):1/resolution:(res_mz*10));
mass_conv=conv(mz(2,:),pdf1,'same')/resolution;


spec_res=mass_conv((resolution*STFT_step):(resolution*STFT_step):((mz_max-mz_min-STFT_dmz+STFT_step)*resolution));
sum_res=sum(res(charge_range,:),1);
figure
lege={};
deconv=[];
hold on
for i=charge_range
    deconv(i,:)=spec_res./sum_res.*res(i,:);
    plot((mz_min+STFT_dmz/2):STFT_step:(mz_max-STFT_dmz/2),deconv(i,:));
    lege=[lege,num2str(i)];
end
plot((mz_min+STFT_dmz/2):STFT_step:(mz_max-STFT_dmz/2),spec_res)
legend(lege)


