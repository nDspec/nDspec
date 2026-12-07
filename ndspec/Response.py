import numpy as np
import copy
import warnings
import scipy.sparse
from astropy.io import fits
from scipy.interpolate import interp1d

from .Operator import nDspecOperator
from .Timing import CrossSpectrum
from . import Plotting

def _rebin_matrix(resp_matrix, old_bounds_lo, old_bounds_hi, new_bounds_lo, new_bounds_hi, renorm=False):
    n_start, n_chans = resp_matrix.shape

    # Find the original-bin index at which each new bin starts:
    starts = np.searchsorted(
        old_bounds_lo,
        new_bounds_lo,
        side="left",
    )

    # The final output bin ends at the end of the original grid:
    stops = np.concatenate(
        (starts[1:], [n_start])
    )

    counts = stops - starts

    # Construct the sparse `inclusion_matrix`
    #
    # If an output bin contains original rows 2, 3, and 4, its row in this
    # matrix contains ones in columns 2, 3, and 4.
    row_indices = np.repeat(
        np.arange(len(new_bounds_lo)),
        counts,
    )
    col_indices = np.arange(n_start)

    inclusion_matrix = scipy.sparse.csr_array(
        (
            np.ones(n_start, dtype=resp_matrix.dtype),
            (row_indices, col_indices),
        ),
        shape=(len(new_bounds_lo), n_start),
    )

    # Match the previous renormalized implementation.
    if renorm:
        inclusion_matrix = scipy.sparse.diags(1.0 / counts) @ inclusion_matrix

    # Rebin all channels simultaneously.
    return inclusion_matrix @ resp_matrix


class ResponseMatrix(nDspecOperator):
    """
    This class handles folding an energy-dependent, multi-dimensional product,
    through a given X-ray instrument response matrix, including the effects of
    both the redistribution matrix and the effective area. 

    Currently the X-ray observatories explicitely supported are NICER, NuSTAR 
    and RXTE. Swift/XRT/XMM/Chandra/Insight-HXMT/Astrosat should be compatible 
    but have not yet been tested. Support for these missions is pending. 
    
    XRISM and Athena are NOT compatible with this code due to a) the large size 
    of their responses and b) the unusual format of the contents of the 
    responses when read with Astropy. Fixes for both of these issues are 
    pending.     
    
    Parameters: 
    -----------  
    resp_path: string 
        The path to the response file (either .rmf or .rsp) to load.
    
    Other parameters:
    -----------------  
    arf_path: string 
        Optional path to an effective area file (.arf) to load along with the 
        redistribution matrix.  Note that some mission tools produce .rmf files 
        which also contain the telescope effective area, in which case loading 
        the arf is not necessary. 
        
    Attributes:
    -----------
    chans: numpy.array(int)
        An array of integers of size (n_chans) representing each channel in the 
        response.
        
    n_chans: int
        The length of the chans array.
    
    emin, emax: numpy.array(float)
        The arrays with the minimum/maximum energies in each channel in the  
        chans array. After rebinning on a new grid, it contains the minimum and  
        maximum energies of each bin in the new grid.
        
    energ_lo, energ_hi: numpy.array(float)
        The arrays with the minimum/maximum energies bins that sample the 
        instrument rmf/arf.
        
    n_energs: int
        The length of the energ_lo/energ_hi arrays.
        
    resp_matrix: scipy.sparse
        The instrument response in sparse matrix form, with size 
        (n_energs x n_chans). Only contains the redistribution matrix if no arf 
        is loaded yet.

    specresp: numpy.array(float)
        The instrument effective area as a function of energy as contained in 
        the arf file.
        
    energ_rebin: bool
        A flag to check whether the response was re-binned over energies, in 
        which case folding requires a renormalization constant to conserve the
        total photon counts  
        
    has_arf: bool
        A flag to check whether only a rmf file has been loaded, or a full 
        rmf+arf response. This varies between observatories.  
        
    mission: str 
        A string which tracks the observatory for which the response is defined. 
        
    instrument: str 
        A string which tracks the instrument for which the response is defined.         
    """ 
    
    def __init__(self, resp_path, arf_path=None):
        self.specresp = None
        self.load_rmf(resp_path)
        if (arf_path is not None):
            self.load_arf(arf_path)
        #add check to also load the arf if provided
        pass
    
    @staticmethod
    def dummy(energy) -> "ResponseMatrix":
        """
        Returns a dummy response matrix with `n` energy bins and `n`
        channels. 

        This is supposed to be used for testing or for data that do not require
        a real instrument response.
        
        Parameters:
        -----------  
        energy: numpy.array(float)
            The energy grid edges for which to generate a dummy response matrix.
            
        Returns:
        --------
        resp: ResponseMatrix
            The dummy response matrix itself.
        """
        resp = ResponseMatrix.__new__(ResponseMatrix)

        n = len(energy) - 1
        resp.energ_lo = resp.emin = energy[:-1]
        resp.energ_hi = resp.emax = energy[1:]
        resp.n_energs = resp.n_chans = n
        resp.chans = np.arange(n)
        
        resp.resp_matrix = scipy.sparse.identity(n, format='csr')
        resp.specresp = None
        resp.has_arf = False
        resp.exposure = 1.0
        resp.mission = "dummy"
        resp.instrument = "dummy"

        return resp
    
    def load_rmf(self,filepath):
        """
        This method loads either a rmf or rsp file (containing the 
        redistribution matrix or full response, respectively), and sets the  
        class attributes from it using astropy.
        
        Parameters:
        -----------             
        filepath: string 
            The path to the .rmf or .rsp file to be loaded.
        """
        
        self.rmfpath = filepath 
        with fits.open(filepath, memmap=False) as response:
            # get all the extension names
            extnames = np.array([h.name for h in response])
            self.bounds = response["EBOUNDS"]
            #figure out the right table to use, and decide 
            #whether we are also loading the arf or not 
            #redo this check some matrices are weird          
           
            if "MATRIX" in extnames:
                h = response["MATRIX"]
                self.has_arf = False
                print("Arf missing, please load it")
            elif "SPECRESP MATRIX" in extnames:
                h = response["SPECRESP MATRIX"]
                self.has_arf = True
                print("Response file includes arf")
            channel_info = self.bounds.data
            data = h.data
            hdr = h.header
            if hdr["HDUCLASS"] != "OGIP":
                raise TypeError("File is not OGIP compliant")   
            self.mission = hdr["TELESCOP"]
            self.instrument = hdr["INSTRUME"]
        
        self.emin = np.array(channel_info.field("E_MIN"))
        self.emax = np.array(channel_info.field("E_MAX"))
        self.chans = np.array(channel_info.field("CHANNEL"))
        self.n_chans = len(self.chans)  

        self.energ_lo = np.array(data.field("ENERG_LO"))
        self.energ_hi = np.array(data.field("ENERG_HI"))
        self.n_energs = len(self.energ_lo)
        
        self.offset = self._get_tlmin(h)
        #by default we assume we're loading a file that was not rebinned in 
        #energy. This is needed to track whether a normalization constant due 
        #to energy rebinning is required when folding
        self.energ_rebin = False
        
        #We only need this information to convert the response to matrix format
        #so there is no need to store these as attributes 
        n_grp = np.array(data.field("N_GRP"))
        f_chan = np.array(data.field("F_CHAN"))
        n_chan = np.array(data.field("N_CHAN"))
        matrix = np.array(data.field("MATRIX"))

        # Need to know if the indices start at 0 or some other value, which is
        # in the `TLMIN#` keyword in the rheader record for F_CHAN:
        # Add 1, as FITS column counts start at 1 but Python indices at 0
        f_chan_column_index = data.names.index("F_CHAN") + 1
        first_channel = int(hdr.get(f"TLMIN{f_chan_column_index}", 0))

        self.resp_matrix = self._read_matrix(n_grp,f_chan,n_chan,matrix,
            n_cols=self.n_chans,first_channel=first_channel)
        return

    def _read_matrix(self,n_grp,f_chan,n_chan,matrix,first_channel=0,n_cols=0):
        """
        This method converts the information in the n_grp, f_chan, n_chan and 
        matrix columns of a response file into a (n_energs x n_chans) matrix.
        
        Parameters:
        ----------- 
        n_grp: np.array(int)
            The number of sets of non-zero elements stored in the matrix. 
        
        f_chan: np.array(int)
            The first channel in each set of non-zero elements stored in the 
            matrix. 
        
        n_chan: np.array(int)
            The number of channels after f_chan that are stored in each set 
            labelled from n_grp.

        matrix: np.array(float)
            The non-zero values of the instrument response stored in each set
            marked by n_grp, starting at channel f_chan and ending at channel
            f_chan+n_chan.

        first_channels: int
            This is an optional parameter but can be used to shift the offsets
            into the `f_chan` array. Depending on the FITS reader you are
            using and if `TLMIN` is not 0, the offsets may not already be
            applied. In that case, these keyword can be used to apply them
            whilst assembling the sparse matrix.

        n_cols: int
            The number of columns (channels) in this matrix.

        Returns:
        --------
        resp_matrix: scipy.sparse.csr_matrix(float)
            The instrument response matrix, loaded in an array of dimensions
            (n_energs x n_chans).
        """
        ptrs = [0]
        indices = []
        data = []

        prev = ptrs[0]

        for i in range(len(f_chan)):
            M = matrix[i]

            fs = f_chan[i]
            ns = n_chan[i]

            # This is a hack so that `zip` works. Not all matrices have
            # `n_chan` and `f_chan` as simple vectors, and some are vectors of
            # vectors.
            if not isinstance(ns, np.ndarray):
                fs = [fs]
                ns = [ns]

            row_len = 0
            for (f, n) in zip(fs, ns):
                # This may seem redundant, but numpy may encode `n` and `f` as
                # int 16, in which case, for large matrices, these numbers
                # overflow. By casting them to Python arbitrary-length
                # integers, the overflows are avoided.
                f = int(f)
                n = int(n)
                if n == 0:
                    # Advance row
                    break
                               
                first = (f - first_channel)

                # Append all of the indices
                indices.extend(np.arange(first, first + n))

                data.extend(M[row_len:row_len + n])
                row_len += n


            next_ptr = row_len + prev
            ptrs.append(next_ptr)
            prev = next_ptr

        return scipy.sparse.csr_matrix(
            (data, indices, ptrs),
            dtype=np.float64,
            shape=(len(f_chan), n_cols),
        )

    def load_arf(self,filepath):
        """
        This method reads an effective area .arf file, and applies it to a
        redistribution matrix previously loaded with the load_rmf method. The
        arf-corrected matrix over-writes the class attribute resp_matrix.
        
        Additionally, the array of effective area vs energy is stored in the 
        specresp class attribute.
        
        Parameters:
        -----------     
        filepath: string 
            The path to the .arf file to be loaded.
        """
    
        self.arfpath = filepath
        self.has_arf = True
        with fits.open(filepath) as response:
            extnames = np.array([h.name for h in response])
            h = response["SPECRESP"]
            data = h.data
            hdr = h.header
            
            if hdr["HDUCLASS"] != "OGIP":
                raise TypeError("File is not OGIP compliant")   
        
        arf_emin = np.array(data.field("ENERG_LO"))
        arf_emax = np.array(data.field("ENERG_HI"))        
        
        if (np.allclose(arf_emin,self.energ_lo) is False or 
            np.allclose(arf_emax,self.energ_hi) is False):
            raise ValueError("Energy grids in rmf and arf do not match")
        
        self.specresp = np.array(data.field("SPECRESP"))
        
        if "EXPOSURE" in list(hdr.keys()):
            self.exposure = hdr["EXPOSURE"]
            print(("Exposure header found in ARF, setting exposure time to"
                  f" {self.exposure} second"))
        else:
            self.exposure = 1.0
            
        
        diag = scipy.sparse.diags(self.specresp * self.exposure, format='csr')
        self.resp_matrix = diag @ self.resp_matrix
        print("Arf loaded")
        return 
        
    def _get_tlmin(self, h):
        """
        Get the tlmin keyword for `F_CHAN`.

        Parameters:
        -----------
        h : an astropy.io.fits.hdu.table.BinTableHDU object
            The extension containing the `F_CHAN` column

        Returns:
        --------
        tlmin : int
            The tlmin keyword
        """
        # get the header
        hdr = h.header
        # get the keys of all
        keys = np.array(list(hdr.keys()))

        # find the place where the tlmin keyword is defined
        t = np.array(["TLMIN" in k for k in keys])

        # get the index of the TLMIN keyword
        tlmin_idx = np.hstack(np.where(t))[0]

        # get the corresponding value
        tlmin = int(list(hdr.items())[tlmin_idx][1])
        return tlmin

    def rebin_channels(self,new_bounds_lo,new_bounds_hi):
        """
        This method rebins the response matrix resp_matrix to an input, 
        continuous grid of channels, and updates the emin, emax and n_chans  
        attributes appropriately. In order to avoid potential issues with gain 
        shifting due bin edges, the method also re-aligns the input grid such 
        that its bounds match the (finer) existing grid. With this method, both 
        the probability to assign an energy channel to a recorded photon, and 
        the total number of photons in the model, are conserved after rebinning.
        
        Parameters:
        -----------    
        new_bounds_lo: np.array(float)
            An array of energies with the lower bound of each energy channel. 
            
        new_bounds_hi: np.array(float)  
            An array of energies with the upper bound of each energy channel.     
        
        Returns:
        --------
        bin_resp: ResponseMatrix
            A ResponseMatrix object containing the same response loaded in the 
            self object, but rebinned over the channel axis to the input grid.
        """
    
        if new_bounds_lo[0] < self.emin[0]:
            raise ValueError("New channel grid below lower limit of existing one")
        if  new_bounds_hi[-1] > self.emax[-1]:
            raise ValueError("New channel grid above upper limit of existing one")
        if len(new_bounds_lo) != len(new_bounds_hi):
            raise TypeError("Lower and upper bounds of new channel grid have different size")
        if len(new_bounds_lo) > self.n_chans:
            raise TypeError("You can not rebin to a finer channel grid")
        #raise error if channels have 0 spacing
        
        #shift the new bounds to coincide match with the existing channel bounds
        new_bounds_lo = self._align_grid(self.emin,new_bounds_lo)
        new_bounds_hi = self._align_grid(self.emax,new_bounds_hi)

        # `rebin_matrix` doesn't know about rows or columns, so to rebin in
        # channels do a (free) transpose and then transpose back after the
        # rebinning.
        rebinned_response = _rebin_matrix(
                self.resp_matrix.T, 
                self.emin, 
                self.emax, 
                new_bounds_lo, 
                new_bounds_hi
        ).T
        
        bin_resp = copy.copy(self)
        bin_resp.emin = new_bounds_lo
        bin_resp.emax = new_bounds_hi
        bin_resp.n_chans = len(new_bounds_lo)
        bin_resp.chans = np.linspace(0,bin_resp.n_chans-1,bin_resp.n_chans)
        bin_resp.resp_matrix = rebinned_response
        return bin_resp

    def rebin_energies(self,factor):
        """
        This method rebins the response matrix resp_matrix in energy by grouping
        the a numer of existing binning (defined by the energ_lo and energ_hi 
        attributes) in coarser bins. The input parameter "factor" controls how 
        many bins of the old grid will be grouped in the new grid. With this 
        method, both the probability to assign an energy channel to a recorded 
        photon, and the total number of photons in the model, are conserved 
        after rebinning.        
        Note that rebinning in energy is VERY dangerous and should only be done
        very carefully.
        
        Parameters:
        -----------   
        factor: integer
            The number of bins of the old energy grid that will be grouped in 
            the new energy grid  
        
        Returns:
        -------- 
        bin_resp: ResponseMatrix
            A ResponseMatrix object containing the same response loaded in the 
            self object, but rebinned over the energy axis to the input grid.
        """    
        
        if factor < 1:
            raise ValueError("You can not rebin to a finer energy grid")

        if (isinstance(factor, int) != True):
            raise TypeError("Rebinning factor must be an integer!") 

        warnings.warn("WARNING: rebinning a response in energy is dangerous, use at your own risk!",
                      UserWarning) 

        new_bounds_lo = self._integer_slice(self.energ_lo,factor)
        new_bounds_hi = np.append(new_bounds_lo[1:],self.energ_hi[-1])
        
        rebinned_response = _rebin_matrix(
                self.resp_matrix,
                self.energ_lo,
                self.energ_hi,
                new_bounds_lo,
                new_bounds_hi,
                renorm=True
        )
        
        bin_resp = copy.copy(self)
        # Use `setattr` as it's for whatever reason not guarunteed that
        # `energ_lo` actually exists?
        setattr(bin_resp, "energ_lo", new_bounds_lo)
        setattr(bin_resp, "energ_hi", new_bounds_hi)
        bin_resp.n_energs = len(new_bounds_lo)
        bin_resp.resp_matrix = rebinned_response
        return bin_resp

    def diagonal_matrix(self,num):
        """
        Returns a diagonal identity matrix, which by definition contains only
        ones on the diagonal and zeroes  otherwise.
        
        Parameters:
        -----------             
        num: int
            The dimension of the desired matrix.
            
        Returns: 
        --------
        diag_resp: np.array(float,float)
            An identity matrix of size (num x num).   
        """
    
        return scipy.sparse.diags(np.ones(num))

    def set_exposure_time(self,time):
        """
        Adjusts the response matrix to a new time. Some mission's FITS files
        do not contain this information and thus need to be set manually.

        Parameters
        ----------
        time : float
            Exposure time of observation.

        Returns
        -------
        None.

        """
        if (isinstance(time, (np.floating, float, int)) != True):
            raise TypeError("Time must be a float or integer")
        
        factor = time/self.exposure
        
        self.resp_matrix = self.resp_matrix*factor
        self.exposure = time        
        return

    def convolve_response(self,model_input,units_in="xspec",units_out="kev"):
        """
        This method applies the response matrix loaded in the class to a user
        defined mode. 
        Two input model normalizations are supported: "rate" normalization, 
        which assumes the input is in units of count rate, or "xspec" 
        normalization, which assumes the model is in units of count rate times
        energy bin width. 
        Two output normalizations are supported: "kev", in which case the model 
        is returned in units of counts/s/kev, or "channel", in which case the  
        model is returned in units of counts/s/channel.
        
        Parameters:
        -----------      
        model_input: np.array(float,float) or CrossSpectrum
            Either a) a 2-d array of size (n_energs x arbirtrary length), 
            containing the input model as a function of energy and optionally an 
            additional quantity (Fourier frequency, time, pulse phase, etc.), 
            or b) a CrossSpectrum object from nDspec, containing the model cross
            spectrum to be folded with the instrument response.
            
        units_in: string, default="xspec"
            A string detailing the normalization of the iinput model. The base 
            "xspec" normalization assumes the input is in units of integrated 
            counts per unit time in each energy bin; "rate" normalization assumes
            the input is in units of integrated count rate per unit time and 
            energy in each bin. 
            
        units_out: string, default="kev"
            A string setting the normalization of the output model. The default 
            "kev" normalizations returns a model in units of counts/s/kev, 
            "channel" instead returns a model in units of counts/s/channel.
        
        Returns:
        -------- 
        conv_model, np.array(float,float) or CrossSpectrum
            Either a) a 2-d array of size (n_chans x arbitrary length), 
            containing the input model as a function of energy channel and a 
            secondary quantity identical to the input model_input (Fourier 
            frequency, time, pulse phase, etc.), or a CrossSpectrum object from
            nDspec, containing the folded model cross spectrum as a function of
            energy channel and Fourier frequency.
        """

        #if passing a nDspec CrossSpectrum object, we are returning a new class 
        #instance, otherwise just a matrix with the folded input model 
        if isinstance(model_input,CrossSpectrum):
            unfolded_model = model_input.cross 
            resp_energs = self._grid_bounds_to_midpoint(self.emin,self.emax)
            output_model = CrossSpectrum(model_input.times,
                                         energ = resp_energs,
                                         freqs = model_input.freqs,
                                         method = model_input.method)
            if hasattr(model_input,"power_spec"):
                output_model.set_psd_weights(model_input.power_spec)
        else: 
           unfolded_model = model_input 
    
        if np.shape(self.resp_matrix)[0] != np.shape(unfolded_model)[0]:
            raise TypeError(("Model energy grid has a different size from"
                             " response"))    

        #all the transpose calls are to get the right format for the matrix 
        #multiplication                 
        if units_in == "rate":
            bin_widths = self.energ_hi-self.energ_lo
            renorm_model = np.multiply(np.transpose(unfolded_model),bin_widths)
            conv_model = renorm_model @ self.resp_matrix
        elif units_in == "xspec":
            trans_model = np.transpose(unfolded_model)
            conv_model = trans_model @ self.resp_matrix
        else:
            raise ValueError(("Please specify units of either count rate or"
                              " count rate normalized to bin width"))
            
        #convert to per kev units if desired:
        if units_out == "kev":
            bin_widths = self.emax-self.emin
            conv_model = conv_model/bin_widths 
        elif units_out != "channel":
            raise ValueError(("Output units incorrect, specify either kev or"
                              " channel"))
        #finally transpose to obtain the correct format 
        conv_model = np.transpose(conv_model)
        
        if isinstance(model_input,CrossSpectrum):
            output_model.cross = conv_model
        else:
            output_model = conv_model                
        return output_model

    def _gain_weights(self,slope,offset):
        """
        This method computes a matrix of weights required to shift a model,
        which has already been folded through the response, from the nominal
        channel grid to one shifted by a gain miscalibration. If gain is 
        miscalibrated, then the true photon energy E' collected by a channel
        with nominal bound E is 
        
        E' = E/slope - offset,
        
        with the offset in units of keV. Each element (h,k) of the weight matrix
        contains the fraction of the starting channel k which overlaps with the
        shifted bounds of channel h, under the assumption that the counts are
        distributed uniformly within each channel.

        Channels whose shifted bounds fall partially or entirely outside of the
        starting grid by definition can not be accounted for correctly. It is up 
        to the user to ensure that these channels at the extremes of the 
        response are ignored during a fit.

        Parameters:
        -----------
        slope: float
            The multiplicative term of the gain shift. A value of 1 corresponds
            to the same energy scale stored in the response.

        offset: float
            The additive term of the gain shift, in units of keV. A value of 0
            corresponds to the same energy scale stored in the response.

        Returns:
        --------
        weights: np.array(float,float)
            The matrix of weights, of size (n_chans x n_chans), to be applied to
            a model folded through the response and expressed in units of counts
            per channel.
        """

        if slope <= 0.:
            raise ValueError("The gain slope must be greater than zero")

        shift_lo = self.emin/slope - offset
        shift_hi = self.emax/slope - offset

        #the overlap between every shifted channel and every nominal channel;
        #the transpose in the first term is to broadcast the shifted grid over
        #the rows and the nominal grid over the columns
        overlap = (np.minimum(shift_hi.reshape(self.n_chans,1),self.emax) -
                   np.maximum(shift_lo.reshape(self.n_chans,1),self.emin))
        overlap = np.clip(overlap,0.,None)
        weights = overlap/(self.emax-self.emin)
        return weights

    def gain_support(self,slope,offset):
        """
        This method is intended to let users identify which channels may need to
        be ignored before applying a given gain shift.

        The method returns the fraction of each shifted channel which is still
        covered by the starting channel grid, for a given gain shift. A value of
        one means the channel is fully supported and accounted for by the grid 
        stored in the response, even when shifting the gain; any value smaller 
        than one means that part of the shifted channel falls outside of the
        instrument grid, and that the model folded in that  channel will be 
        under-estimated unphysically.

        Parameters:
        -----------
        slope: float
            The multiplicative term of the gain shift.

        offset: float
            The additive term of the gain shift, in units of keV.

        Returns:
        --------
        support: np.array(float)
            An array of size (n_chans), containing the supported fraction of
            each channel in the shifted grid.
        """

        support = np.sum(self._gain_weights(slope,offset),axis=1)
        return support

    def apply_gain(self,array,slope=1.0,offset=0.0,units="kev"):
        """
        This method applies a gain shift to an array which has already been
        folded through the instrument response, by re-distributing it from the
        starting channel grid to one displaced by the gain.

        The units of the input and output arrays are identical, and need to
        match those used when calling the convolve_response method. Note that
        the output is always normalized by the width of the nominal channels,
        because that is the grid over which the data is defined; the narrowing
        (or widening) of the channels caused by the slope term is a genuine
        physical effect and is preserved.

        Parameters:
        -----------
        array: np.array(float) or np.array(float,float)
            Either a 1-d array of size (n_chans), or a 2-d array of size
            (n_chans x arbitrary length), containing a model which has already
            been folded through the response.

        slope: float, default=1.0
            The multiplicative term of the gain shift.

        offset: float, default=0.0
            The additive term of the gain shift, in units of keV.

        units: string, default="kev"
            A string setting the normalization of the input and output arrays,
            identical to the units_out parameter of the convolve_response
            method. The default "kev" assumes units of counts/s/keV, "channel"
            instead assumes units of counts/s/channel.

        Returns:
        --------
        shift_array: np.array(float) or np.array(float,float)
            The input array, re-distributed over the shifted channel grid. The
            size and normalization are identical to those of the input.
        """

        if np.shape(array)[0] != self.n_chans:
            raise TypeError(("Input array has a different size from the channel"
                             " grid stored in the response"))
        weights = self._gain_weights(slope,offset)
        chan_widths = self.emax - self.emin

        if units == "kev":
            if array.ndim == 1:
                shift_array = np.matmul(weights,array*chan_widths)/chan_widths
            else:
                shift_array = np.matmul(weights,
                                        array*chan_widths.reshape(self.n_chans,1))
                shift_array = shift_array/chan_widths.reshape(self.n_chans,1)
        elif units == "channel":
            shift_array = np.matmul(weights,array)
        else:
            raise ValueError(("Units incorrect, specify either kev or"
                              " channel"))
        return shift_array           
              
    def unfold_response(self,array,units_in="kev"):    
        """
        Unfolds an array through the instrument response. Note that plotting 
        data in this fashion can be EXTREMELY misleading and should be done 
        with care. In nDspec we define an unfolded model as:
        unfolded(H) = counts(H)/exposure*sum(rmf*arf)*f(H),
        where H is a given bounds in energy channels, exposure is the exposure 
        time of the observation, rmf*arf is the instrument response, and the sum 
        is carried out every the energy bins of the response, and f(H) is a 
        factor which carries some assumption must make about the form of the 
        source model. In nDspec, like in ISIS, we assume this is a powerlaw 
        with photon index -2, which is fairly standard for X-ray sources.Users 
        also need to specify whether the input array is in units of counts/s/keV 
        or counts/s/channel; if they do so correctly, the output of this method  
        is in photon density - counts/s/keV/cm^2. Assuming 0 background, this 
        definition of unfolding is identical to Isis, regardless of model 
        choice, and Xspec, as long as the model is a constant in each energy 
        bin. Converting to flux units - ie, energy/s/area, then requires 
        multiplying the output of this method by H^2, identically to the 
        "eeunfold" method in Xspec. 
        Unlike Isis and Xspec, this method also supports unfolding two-d arrays,
        e.g. cross spectra. 
        
        Parameters:
        -----------             
        array: np.array(int,int)
            The input array to be unfolded, of size (n_energs,arbitrary). 
            In the x-axis it needs to be defined over the instrument energy 
            grid, in the y-axis it can be any size (e.g., over a grid of Fourier
            frequencies).
            
        Returns: 
        -------- 
        unfold_model: np.array(float,float)
            The array unfolded through the instrument response, of size 
            (n_chans,arbitrary), defined over the energy bounds of each channel 
            in the response. The y-axis is identical to the input.
        """
        #reshaping the input array needed to treat a 1d array like a 2d one and
        #use the same array operations later
        if (array.size == self.n_chans):
            array = array.reshape(self.n_chans,1)         
        #reshaping the energy and channel arrays is necessary to get the right 
        #dimensions when unfolding 2d arrays 
        #the extra factors weights/chan_scale come from assuming that the model 
        #is a powerlaw in energy with gamma=-2
        energy_widths = self.energ_hi - self.energ_lo 
        weights = energy_widths/(self.energ_lo*self.energ_hi)
        chan_scale = 1.0/(self.emin*self.emax)
        unfold_matrix = scipy.sparse.diags(weights) @ self.resp_matrix
        unfold_array = np.asarray(unfold_matrix.sum(axis=0)).ravel()
        #fix the warning when unfolding 
        unfold_array[unfold_array==0] = 1e-50       
        unfold_array = unfold_array.reshape(self.n_chans,1)
        chan_scale = chan_scale.reshape(self.n_chans,1)

        if units_in == "channel":
            unfold_model = array*chan_scale/unfold_array
        elif units_in == "kev":
            channel_widths = (self.emax - self.emin).reshape(self.n_chans,1)
            unfold_model = array*channel_widths*chan_scale/unfold_array
        else:
            raise ValueError("Specify whether the input array is normalized per channel or per keV")
        
        #if we had a 1d array as input, we convert back to a 1d array; otherwise 
        #this confuses matplotlib and produces weird plots
        if (unfold_model.size == self.n_chans):
            unfold_model = unfold_model.reshape(self.n_chans)      
 
        return unfold_model

    def plot_response(self,plot_type="channel",return_plot=False,resp_kwargs=None):
        """
        Plots the instrument response as a function of incoming energy and 
        instrument channel. For ease of visualization, the z-axis plots 
        the base-10 logarithm of the response matrix. 
        
        Parameters:
        -----------             
        plot_type: string, default="channel"
            Sets the units of the X-axis to be either the channel number (by 
            default) or the bounds of each channel (plot_type="energy").

        resp_kwargs: dict, default=None 
            Keyword arguments for the two-d response plot
        
        Returns: 
        --------
        fig: matplotlib.figure, optional 
            The plot object produced by the method.
            
        panel: matplotlib.axes, optional 
            The panel containing the plot produced by the method.
        """
    
        plot_layout = Plotting.make_layout(figsize=(6.5,4.5))
        fig, panel = Plotting.make_panels(plot_layout)
        
        if plot_type == "channel":
            x_axis = self.chans
            x_label = "Channel"
        elif plot_type == "energy":
            x_axis = (self.emax+self.emin)/2.
            x_label = "Bounds (keV)"
        else:
            raise TypeError("Specify either channel or energy for the x-axis")
                
        energy_array = (self.energ_hi+self.energ_lo)/2.

        data = Plotting.make_mesh_data(x_points=x_axis,
                                       y_points=energy_array,
                                       z_values=np.ma.log10(self.resp_matrix.toarray()),
                                       x_label=x_label,
                                       y_label="Energy (keV)",
                                       z_label="log10(Response)",
        )

        mesh = Plotting.draw_colormesh_panel(panel,data,
                                             log_yaxis=False,
                                             mesh_kwargs=resp_kwargs)
        
        if return_plot is True:
            return fig, panel
        else:
            return   
        
    def plot_arf(self,return_plot=False,arf_kwargs=None):
        """
        Plots the instrument effective area, if one has been loaded, as a 
        function of energy. 
        
        Parameters:
        -----------             
        plot_scale: string, default="log"
            Switches between log10(arf) (plot_scale="log", the default behavior)
            and just the arf (plot_scale="lin").

        arf_kwargs: dict, default=None 
            Keyword arguments for the arf plot
            
        Returns: 
        --------
        fig: matplotlib.figure, optional 
            The plot object produced by the method.
        
        panel: matplotlib.axes, optional 
            The panel containing the plot produced by the method.
        """
    

        energy_array = (self.energ_hi+self.energ_lo)/2.
        if self.specresp is None:
            arf_array = np.sum(self.resp_matrix,axis=1)
        else:
            arf_array = self.specresp

        plot_layout = Plotting.make_layout(figsize=(6.5,4.5))
        fig, panel = Plotting.make_panels(plot_layout)            

        data = Plotting.make_panel_data(model_points=energy_array,
                                        model_vals=arf_array,                               
                                        x_label="Energy (keV)",
                                        y_label="Effective area (cm$^{2}$)",)        
            
        Plotting.draw_main_panel(panel,data,draw_data=False,draw_model=True,
                                 model_kwargs=arf_kwargs) 
        
        if return_plot is True:
            return fig, panel 
        else:
            return           
