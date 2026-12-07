import sys
import os
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath('__file__/ndspec/'))))

from ndspec.Response import ResponseMatrix

import pytest

#if xspec is not present that's fine, the tests will be skipped for it anyway
try:
    from xspec import *
except ImportError:
    xspec = None

class TestResponse(object):

    @classmethod
    def setup_class(cls):
        cls.rmffile = os.getcwd()+"/ndspec/tests/data/nicer.rmf"
        cls.response = ResponseMatrix(cls.rmffile)
        cls.arffile = os.getcwd()+"/ndspec/tests/data/nicer.arf"
        return
        
    def test_response_exists(self):
        response = ResponseMatrix(self.rmffile)
        self.response.load_arf(self.arffile)
  
    def test_rmf_has_correct_attributes(self):
        assert hasattr(self.response, "energ_lo"), "row missing in rmf file"
        assert hasattr(self.response, "energ_hi"), "row missing in rmf file"
        assert hasattr(self.response, "emin"), "row missing in rmf file"
        assert hasattr(self.response, "emax"), "row missing in rmf file"
        assert hasattr(self.response, "n_chans"), "row missing in rmf file"
        assert hasattr(self.response, "n_energs"), "row missing in rmf file"
        assert hasattr(self.response, "chans"), "row missing in rmf file"
        assert hasattr(self.response, "resp_matrix"), "row missing in rmf file"
        assert hasattr(self.response, "specresp"), "row missing in rmf file"
    
    def test_dummy_response_constructor(self):
        n = 50
        energy = np.geomspace(0.1, 10, n + 1)
        dummy = ResponseMatrix.dummy(energy)
        
        assert dummy.n_chans == n
        assert dummy.n_energs == n
        assert dummy.resp_matrix.shape == (n, n)

        # Check that this is indeed an identity matrix:
        assert np.allclose(dummy.resp_matrix.toarray(), np.eye(n)) == True
    
    #compare the convolution with the nicer response to that in xspec 
    #skipped on the github CLI because we can't install 3gb worth of heasoft 
    #every time
    @pytest.mark.xspec
    def test_nicer_convolution_comparison(self):
        nicer_resp = ResponseMatrix(os.getcwd()+"/ndspec/tests/data/nicer.rmf")
        nicer_resp.load_arf(os.getcwd()+"/ndspec/tests/data/nicer.arf") 
        Xset.chatter = 0
        AllData.clear()
        AllModels.clear()
        placeholder = Spectrum(os.getcwd()+"/ndspec/tests/data/nicer_unbinned.pha")
        placeholder.response = os.getcwd()+"/ndspec/tests/data/nicer.rmf"
        placeholder.response.arf = os.getcwd()+"/ndspec/tests/data/nicer.arf"
        m1 = Model("powerlaw")
        m1.powerlaw.PhoIndex = 2. 
        Plot.device = ""
        Plot.xLog = True
        Plot.yLog = False 
        Plot.xAxis = "channel"      
        Plot("ldata")
        modVals = np.array(Plot.model())        
        model_values = np.array(m1.values(1))
        model_energies = np.array(m1.energies(1))
        bin_widths = np.diff(model_energies)
        convolved_model = nicer_resp.convolve_response(
                                        model_values,
                                        units_in="xspec",
                                        units_out="channel")
        convolved_rebinned = nicer_resp.convolve_response(
                                           model_values/bin_widths,
                                           units_in="rate",
                                           units_out="channel")
        assert np.allclose(modVals[:-1],convolved_model[:-1],rtol=1e-6,atol=1e-6) == True
        assert np.allclose(modVals[:-1],convolved_rebinned[:-1],rtol=1e-6,atol=1e-6) == True

    #compare the convolution with the nustar response to that in xspec       
    #skipped on the github CLI because we can't install 3gb worth of heasoft 
    #every time
    @pytest.mark.xspec 
    def test_nustar_convolution_comparison(self):
        nustar_fpma = ResponseMatrix(os.getcwd()+"/ndspec/tests/data/nustar_fpma.rmf")
        nustar_fpma.load_arf(os.getcwd()+"/ndspec/tests/data/nustar_fpma.arf") 
        Xset.chatter = 0
        AllData.clear()
        AllModels.clear()
        placeholder = Spectrum(os.getcwd()+"/ndspec/tests/data/nustar_fpma.pha")
        placeholder.response = os.getcwd()+"/ndspec/tests/data/nustar_fpma.rmf"
        placeholder.response.arf = os.getcwd()+"/ndspec/tests/data/nustar_fpma.arf"
        m1 = Model("powerlaw")
        m1.powerlaw.PhoIndex = 2.      
        Plot.device = ""
        Plot.xLog = True
        Plot.yLog = False 
        Plot.xAxis = "channel"      
        Plot("ldata")
        modVals = np.array(Plot.model())   
        model_values = np.array(m1.values(1))
        model_energies = np.array(m1.energies(1))
        bin_widths = np.diff(model_energies)
        convolved_model = nustar_fpma.convolve_response(
                                      model_values,
                                      units_in="xspec",
                                      units_out="channel")
        convolved_rebinned = nustar_fpma.convolve_response(
                                         model_values/bin_widths,
                                         units_in="rate",
                                         units_out="channel")
        assert np.allclose(modVals[:-1],convolved_model[:-1],rtol=1e-6) == True
        assert np.allclose(modVals[:-1],convolved_rebinned[:-1],rtol=1e-6) == True

    #compare the convolution with the rxte response to that in xspec
    #skipped on the github CLI because we can't install 3gb worth of heasoft 
    #every time
    @pytest.mark.xspec
    def test_rxte_convolution_comparison(self):
        rxte_pca = ResponseMatrix(os.getcwd()+"/ndspec/tests/data/rxte.rsp")
        Xset.chatter = 0
        AllData.clear()
        AllModels.clear()
        placeholder = Spectrum(os.getcwd()+"/ndspec/tests/data/rxte.pha")
        placeholder.response = os.getcwd()+"/ndspec/tests/data/rxte.rsp"
        m1 = Model("powerlaw")
        m1.powerlaw.PhoIndex = 2.   
        Plot.device = ""
        Plot.xLog = True
        Plot.yLog = False 
        Plot.xAxis = "channel"    
        Plot("ldata")
        modVals = np.array(Plot.model())        
        model_values = np.array(m1.values(1))
        model_energies = np.array(m1.energies(1))
        bin_widths = np.diff(model_energies)
        convolved_model = rxte_pca.convolve_response(
                                   model_values,
                                   units_in="xspec",
                                   units_out="channel")
        convolved_rebinned = rxte_pca.convolve_response(
                                      model_values/bin_widths,
                                      units_in="rate",
                                      units_out="channel")
        assert np.allclose(modVals[:-1],convolved_model[:-1],rtol=1e-6) == True
        assert np.allclose(modVals[:-1],convolved_rebinned[:-1],rtol=1e-6) == True

    #compare the convolution with the xrt response to that in xspec
    #skipped on the github CLI because we can't install 3gb worth of heasoft 
    #every time
    @pytest.mark.xspec
    def test_xrt_convolution_comparison(self):
        xrt_resp = ResponseMatrix(os.getcwd()+"/ndspec/tests/data/xrt.rmf")
        xrt_resp.load_arf(os.getcwd()+"/ndspec/tests/data/xrt.arf") 
        Xset.chatter = 0
        AllData.clear()
        AllModels.clear()
        placeholder = Spectrum(os.getcwd()+"/ndspec/tests/data/xrt.pha")
        placeholder.response = os.getcwd()+"/ndspec/tests/data/xrt.rmf"
        placeholder.response.arf = os.getcwd()+"/ndspec/tests/data/xrt.arf"
        m1 = Model("powerlaw")
        m1.powerlaw.PhoIndex = 2.  
        Plot.device = ""
        Plot.xLog = True
        Plot.yLog = False 
        Plot.xAxis = "channel"      
        Plot("ldata")
        modVals = np.array(Plot.model())    
        model_values = np.array(m1.values(1))
        model_energies = np.array(m1.energies(1))
        bin_widths = np.diff(model_energies)
        convolved_model = xrt_resp.convolve_response(
                                   model_values,
                                   units_in="xspec",
                                   units_out="channel")
        convolved_rebinned = xrt_resp.convolve_response(
                                      model_values/bin_widths,
                                      units_in="rate",
                                      units_out="channel")
        assert np.allclose(modVals[:-1],convolved_model[:-1],rtol=1e-6) == True
        assert np.allclose(modVals[:-1],convolved_rebinned[:-1],rtol=1e-6) == True

    #compare the convolution with the xmm/epic response to that in xspec
    #skipped on the github CLI because we can't install 3gb worth of heasoft 
    #every time
    @pytest.mark.xspec
    def test_xmm_convolution_comparison(self):
        xmm_resp = ResponseMatrix(os.getcwd()+"/ndspec/tests/data/xmm.rmf")
        xmm_resp.load_arf(os.getcwd()+"/ndspec/tests/data/xmm.arf") 
        Xset.chatter = 0
        AllData.clear()
        AllModels.clear()
        placeholder = Spectrum(os.getcwd()+"/ndspec/tests/data/xmm.pha")
        placeholder.response = os.getcwd()+"/ndspec/tests/data/xmm.rmf"
        placeholder.response.arf = os.getcwd()+"/ndspec/tests/data/xmm.arf"
        m1 = Model("powerlaw")
        m1.powerlaw.PhoIndex = 2.  
        Plot.device = ""
        Plot.xLog = True
        Plot.yLog = False 
        Plot.xAxis = "channel"   
        Plot("ldata")
        modVals = np.array(Plot.model())        
        model_values = np.array(m1.values(1))
        model_energies = np.array(m1.energies(1))
        bin_widths = np.diff(model_energies)
        convolved_model = xmm_resp.convolve_response(
                                   model_values,
                                   units_in="xspec",
                                   units_out="channel")
        convolved_rebinned = xmm_resp.convolve_response(
                                      model_values/bin_widths,
                                      units_in="rate",
                                      units_out="channel")
        assert np.allclose(modVals[:-1],convolved_model[:-1],rtol=1e-6) == True
        assert np.allclose(modVals[:-1],convolved_rebinned[:-1],rtol=1e-6) == True

    #test that we can't convolve models with the wrong number of channels
    def test_model_grid_match(self):
        wrong_gridsize_model = np.linspace(2,-2,self.response.n_energs-1)
        with pytest.raises(TypeError):
            wrong_grid_convolution = self.response.convolve_response(
                                                   wrong_gridsize_model)

    #test that the code checks for the OGIP flag in the header of a rmf
    def test_rmf_ogip_error(self):
        wrong_rmf = os.getcwd()+"/ndspec/tests/data/nicer_notogip.rmf"
        with pytest.raises(TypeError):
            wrong_response = ResponseMatrix(wrong_rmf)

    #test that the code checks for the OGIP flag in the header of a arf            
    def test_arf_ogip_error(self):
        wrong_arf = os.getcwd()+"/ndspec/tests/data/nicer_notogip.arf"
        right_response = ResponseMatrix(self.rmffile)
        with pytest.raises(TypeError):
            right_response.load_arf(wrong_arf)
 
     #test that the code forces the ebounds to be the same in the rmf and arf
    def test_matching_energy_grids(self):
        xrt_arf = os.getcwd()+"/ndspec/tests/data/xrt_wt.arf"
        nicer_response = ResponseMatrix(self.rmffile)
        with pytest.raises(ValueError):
            nicer_response.load_arf(xrt_arf)
 
    #test that rebinning to weird grids raises the appropriate errors           
    def test_rebin_grid(self):
        new_bounds_lo = np.array([0.1,0.3,0.6,1,1.5,2,2.13,2.21,2.3,2.4,2.52,
                                  2.6,2.9,3.,3.5,4.,4.12,4.25,4.4,4.54,5,
                                  5.5,5.75,6,6.1,6.3,6.4,6.8,7,7.2,7.3,7.35,7.6,
                                  8,9.5])
        new_bounds_hi = np.array([0.3,0.6,1,1.5,2,2.13,2.21,2.3,2.4,2.52,2.6,
                                  2.9,3.,3.5,4.,4.12,4.25,4.4,4.54,5,5.5,5.75,6,
                                  6.1,6.3,6.4,6.8,7,7.2,7.3,7.35,7.6,8,9.5,10.])
        with pytest.raises(ValueError):
            new_bounds_lo[0] = -0.01
            rebin = self.response.rebin_channels(new_bounds_lo,new_bounds_hi)
        with pytest.raises(ValueError):
            new_bounds_lo[0] = 0.1
            new_bounds_hi[len(new_bounds_hi)-1] = 30.
            rebin = self.response.rebin_channels(new_bounds_lo,new_bounds_hi)
        with pytest.raises(TypeError):
            new_bounds_hi[len(new_bounds_hi)-1] = 10.
            new_bounds_wrong = new_bounds_hi[1:]
            rebin = self.response.rebin_channels(new_bounds_lo,new_bounds_wrong)
        with pytest.raises(TypeError):
            new_bounds_fine = np.linspace(0.1,10.,4001)
            new_bounds_fine_lo = new_bounds_fine[:len(new_bounds_fine)-1]
            new_bounds_fine_hi = new_bounds_fine[1:]
            rebin = self.response.rebin_channels(new_bounds_fine_lo,new_bounds_fine_hi)
        with pytest.raises(TypeError):
            rebin = self.response.rebin_energies(factor=1.9)     
        with pytest.raises(ValueError):
            rebin = self.response.rebin_energies(factor=0.5)
        with pytest.warns(UserWarning):
            rebin = self.response.rebin_energies(factor=2)   

    def test_response_plot(self):
        with pytest.raises(TypeError):
            self.response.plot_response(plot_type="wrong_type")
            
    def test_arf_plot(self):
        with pytest.raises(TypeError):
            self.response.plot_arf(plot_scale="wrong_scale")              

    def test_exposure_time(self):
        current_exposure = self.response.exposure
        current_resp_grid = self.response.resp_matrix
        self.response.set_exposure_time(10*current_exposure)
        assert np.allclose(self.response.exposure,10*current_exposure) == True
        assert np.allclose(self.response.resp_matrix.toarray(),10*current_resp_grid.toarray()) == True
        
        with pytest.raises(TypeError):
            self.response.set_exposure_time("str")       
        
        return
    
    #this is used as a model to test the gain functions of the class     
    def gain_model_setup(self):
        chan_bounds = 0.5*(self.response.emax+self.response.emin)
        model = np.exp(-0.5*((chan_bounds-5.)/0.2)**2)
        return chan_bounds, model

    #test that gain at unity does not shift anything 
    def test_gain_nominal_scale(self):
        chan_bounds, model = self.gain_model_setup()
        assert np.allclose(self.response.apply_gain(model,1.,0.),model) == True
        assert np.allclose(self.response.gain_support(1.,0.),1.) == True
 
    #test that shifting the gain moves a feature as one would expect
    def test_gain_shift_direction(self):
        chan_bounds, model = self.gain_model_setup()
        offset = 0.1
        shift_model = self.response.apply_gain(model,1.,offset)
        peak_start = chan_bounds[np.argmax(model)]
        peak_shift = chan_bounds[np.argmax(shift_model)]
        a_tol = 0.5*np.max(self.response.emax-self.response.emin)
        assert np.isclose(peak_shift,peak_start+offset,atol=a_tol) == True
        slope = 1.05
        shift_model = self.response.apply_gain(model,slope,0.)
        peak_shift = chan_bounds[np.argmax(shift_model)]
        assert np.isclose(peak_shift,slope*peak_start,atol=a_tol) == True
 
    #test that shifting the gain conserves the total number of counts in the 
    #model, as long as every channel it covers remains within the channel grid
    def test_gain_conserves_counts(self):
        chan_bounds, model = self.gain_model_setup()
        chan_widths = self.response.emax-self.response.emin
        shift_model = self.response.apply_gain(model,1.02,0.1)
        r_tol = 1e-6
        assert np.isclose(np.sum(shift_model*chan_widths),
                          np.sum(model*chan_widths),rtol=r_tol) == True
        shift_model = self.response.apply_gain(model,1.02,0.1,units="channel")
        assert np.isclose(np.sum(shift_model),np.sum(model),rtol=r_tol) == True
 
    #test that the channels at the edges of the grid are only partially 
    #supported once the gain is shifted, since they are displaced outside of 
    #the grid stored in the response
    def test_gain_support(self):
        a_tol = 1e-3
        support = self.response.gain_support(1.,0.5)
        assert np.all(support <= 1.+a_tol) == True
        assert support[0] < 1.
        support = self.response.gain_support(1.,-0.5)
        assert np.all(support <= 1.+a_tol) == True
        assert support[len(support)-1] < 1.
 
    #test that two-dimensional models are shifted identically to one 
    #dimensional ones, in every column
    def test_gain_twod_model(self):
        chan_bounds, model = self.gain_model_setup()
        model_twod = np.column_stack((model,2.*model))
        shift_twod = self.response.apply_gain(model_twod,1.02,0.1)
        shift_oned = self.response.apply_gain(model,1.02,0.1)
        assert np.shape(shift_twod) == np.shape(model_twod)
        assert np.allclose(shift_twod[:,0],shift_oned) == True
        assert np.allclose(shift_twod[:,1],2.*shift_oned) == True
 
    #test that the class does not allow unphysical gain shifts, arrays defined 
    #over the wrong channel grid, or unsupported units
    def test_gain_errors(self):
        chan_bounds, model = self.gain_model_setup()
        with pytest.raises(ValueError):
            shift_model = self.response.apply_gain(model,0.,0.)
        with pytest.raises(ValueError):
            shift_model = self.response.apply_gain(model,-1.,0.)
        with pytest.raises(TypeError):
            shift_model = self.response.apply_gain(model[1:],1.,0.1)
        with pytest.raises(ValueError):
            shift_model = self.response.apply_gain(model,1.,0.1,units="wrong")
        return
