#include "command.h"
#include "math/math.h"
#include "dwi/micro/atoms.h"

using namespace MR;
using namespace App;
using namespace MR::DWI::Micro;

void usage ()
{
  AUTHOR = "Siebe Leysen (siebe.leysen@kuleuven.be)";
  SYNOPSIS = "Write LoRE-SD's response atoms for a shell table, as a matrix for dwirecon -atoms";
  DESCRIPTION
  + "Each row is one atom (a zonal Gaussian over the LoRE-SD grid of Da, Dr and T2), with columns ordered shell-major: "
    "shell 0 orders l = 0, 2, ..., lmax, then shell 1, and so on, in the order of the shell table. Atoms are normalised "
    "to 1 at order 0 of the first b = 0 shell, and orders l > 0 are zero for isotropic encodings, exactly as in "
    "LoRE-SD's rf.mif output (no sqrt(4 pi/(2l+1)) factor). The grid must match the one LoRE-SD was run with.";
  ARGUMENTS
  + Argument ("shells", "shell table: one row per shell, columns b (s/mm^2), b_delta, TE (ms)").type_file_in()
  + Argument ("out", "output matrix (atoms x shells*orders)").type_file_out();
  OPTIONS
  + Option ("lmax", "maximum harmonic order (default: 8)") + Argument ("order").type_integer (0, 16)
  + Option ("grid_da", "number of axial diffusivities (default: 7)") + Argument ("n").type_integer (2)
  + Option ("grid_dr", "number of radial diffusivities (default: 7)") + Argument ("n").type_integer (2)
  + Option ("grid_t2", "number of T2 values (default: 7)") + Argument ("n").type_integer (2);
}

void run ()
{
  const Eigen::MatrixXd shells = load_matrix<double> (argument[0]);
  if (shells.cols() != 3) throw Exception ("shell table must have 3 columns");
  const int lmax = get_option_value ("lmax", 8), n = lmax/2+1;
  const auto atoms = lore_atoms (shells, lmax, get_option_value ("grid_da", 7), get_option_value ("grid_dr", 7), get_option_value ("grid_t2", 7));
  Eigen::MatrixXd K (atoms.size(), shells.rows()*n);
  for (size_t k = 0; k < atoms.size(); ++k)
    for (int j = 0; j < shells.rows(); ++j)
      K.row(k).segment (j*n, n) = atoms[k].row(j);
  save_matrix (K, argument[1]);
  CONSOLE (str(atoms.size()) + " atoms, " + str(shells.rows()) + " shells, " + str(n) + " orders");
}
