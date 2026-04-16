#try to understand index ellipsoid first

#wave propagation in an ainsotropic medium, D is not parallel to E due to the anisotropic dielectric tensor

#(1) fundamentally we are solving the Maxwell equation of self-consistent plane wave propagation in an anisotropic medium. 
#(2) the eigen space of the dielectric tensor, it also determines the three eigen phase velocity in terms of n_i and associated 
# eigen orientations of D.  
# (3) For a constant energy density, the total vector D is on an ellipsoidal surface defined by the three n_i. 
# (4) when considering a plane wave propagating in orientation k, it is essentially project the 3D eigenspace of dielectric tensor 
# on the plane normal to k, by intersecting the ellipsoidal surface with the plane, it results an ellipse, 
# whose long and short axes are the eigen refractive index and eigen vectors in this 2D plane.
# (5) when calculating the phase velocity of D, one should decomposite D into eigen vector first.



def find_beta(n):
    return np.arccos(n)

def find_gamma(n1,n2):
    return np.arctan2(n1,n2)

def find_phi_ord(n_ord,wavelength,res):
    return (2.*np.pi*n_ord*res)/wavelength

def find_phi_ext(n_ext_beta,wavelength,res):
    return (2.*np.pi*n_ext_beta*res)/wavelength

def find_n_ext_beta(no,ne,beta):
    return no*ne/np.sqrt((no*np.sin(beta))**2+(ne*np.cos(beta))**2)


def jones_matrix_single(gamma,phi_ext,phi_ord):
    jones = np.zeros((2,2), dtype = complex)
    cosine = np.cos(gamma)
    cossq = cosine*cosine
    sine = np.sin(gamma)
    sinsq = sine*sine
    ephie = np.exp(1j*phi_ext)
    ephio = np.exp(1j*phi_ord)
    jones[0][0] = cossq*ephio+sinsq*ephie
    jones[0][1] = cosine*sine*(ephie-ephio)
    jones[1][0] = cosine*sine*(ephie-ephio)
    jones[1][1] = sinsq*ephio+cossq*ephie
    return jones
    

def jones_matrix_sphericaldrop(N):

    lx = np.size(N, 0)
    ly = np.size(N, 1)
    lz = np.size(N, 2)

    wavelength = 450e-9
    a = 10e-6/lz
    no = 1.55
    ne = 1.70

    J = np.asarray([[np.identity(2)]*lx]*ly, dtype = complex)
    
    for k in range(lz):
        for i in range(lx):
            for j in range(ly):
                Nlength = np.sqrt(N[i, j, k, 0]**2 + N[i, j, k, 1]**2 + N[i, j, k, 2]**2)
                
                gamma = find_gamma(N[i, j, k, 0]/Nlength, N[i, j, k, 1]/Nlength)
                beta = find_beta(N[i, j, k, 2]/Nlength)
                
                neb = find_n_ext_beta(no,ne,beta)
                phie = find_phi_ext(neb,wavelength,a)
                phio = find_phi_ord(no,wavelength,a)
                J[i][j] = np.dot(jones_matrix_single(gamma,phie,phio),J[i][j])

    return J



def jones_matrix(N, wavelength = 450e-9, a = 1e-6, no = 1.55, ne = 1.70,
                 flag_save = False, filename = None):

    lx = np.size(N, 0)
    ly = np.size(N, 1)
    lz = np.size(N, 2)

    nx = N[:, :, :, 0]
    ny = N[:, :, :, 1]
    nz = N[:, :, :, 2]

    gamma = np.arctan2(nx, ny)
    beta = np.arccos(nz)

    J = np.asarray([[np.identity(2)]*lx]*ly, dtype = complex)
    
    for k in range(lz):
        for i in range(lx):
            for j in range(ly):
                
                neb = find_n_ext_beta(no,ne,beta[i, j, k])
                phie = find_phi_ext(neb,wavelength,a)
                phio = find_phi_ord(no,wavelength,a)
                J[i][j] = np.dot(jones_matrix_single(gamma[i,j,k],phie,phio),J[i][j])

    if flag_save:
        np.savez(filename, J = J)
        print("saved into" + filename)

    return J

def image_given_jms(jms, p_angle, a_angle):

    lx = np.size(jms, 0)
    ly = np.size(jms, 1)

    polarizer = np.asarray(((np.cos(p_angle)**2,np.sin(p_angle)*np.cos(p_angle)),(np.sin(p_angle)*np.cos(p_angle),(np.sin(p_angle)**2))), dtype = complex)
    analyzer = np.asarray(((np.cos(a_angle)**2,np.sin(a_angle)*np.cos(a_angle)),(np.sin(a_angle)*np.cos(a_angle),(np.sin(a_angle)**2))), dtype = complex)
    
    im = np.zeros((int(lx),int(ly)))
    
    for i in np.arange(int(lx)):
        for j in np.arange(int(ly)):
            
            Exy = np.dot(analyzer,np.dot(jms[i, j],polarizer))
            Ex = Exy[0][0]
            Ey = Exy[1][0]
            Int = Ex*np.conj(Ex)+Ey*np.conj(Ey)
            im[i,j] = np.real(Int)
            
    return im


def JM_Image_single_wavelength(N, p_angle, a_angle, wavelength, no, ne, resolution):
    J = jones_matrix(N, wavelength = wavelength, a = resolution, no = no, ne = ne,
                 flag_save = False, filename = None)
    return image_given_jms(J, p_angle, a_angle)


def JM_Image_multi_wavelength(N, p_angle, a_angle, wavelength_list, intensity_list, no_list, ne_list, resolution):

    lx = np.size(N, 0)
    ly = np.size(N, 1)

    img = np.zeros((lx, ly))
    for i in range(len(wavelength_list)):
        J = jones_matrix(N, wavelength_list[i], a = resolution, no = no_list[i], ne = ne_list[i],
                 flag_save = False, filename = None)
        img += image_given_jms(J, p_angle, a_angle) * np.sqrt(intensity_list[i])

    return img
