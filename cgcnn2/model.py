import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvLayer(nn.Module):
    """
    Crystal graph convolution: updates the features of every atom from its
    neighbors and the bonds to them.

    Args:
        atom_fea_len (int): Number of hidden atom features.
        nbr_fea_len (int): Number of bond features.
    """

    def __init__(self, atom_fea_len: int, nbr_fea_len: int) -> None:
        super().__init__()
        self.atom_fea_len = atom_fea_len
        self.nbr_fea_len = nbr_fea_len
        self.fc_full = nn.Linear(2 * atom_fea_len + nbr_fea_len, 2 * atom_fea_len)
        self.bn1 = nn.BatchNorm1d(2 * atom_fea_len)
        self.bn2 = nn.BatchNorm1d(atom_fea_len)
        self.softplus = nn.Softplus()

    def forward(
        self,
        atom_in_fea: torch.Tensor,
        nbr_fea: torch.Tensor,
        nbr_fea_idx: torch.Tensor,
    ) -> torch.Tensor:
        """
        `N` is the number of atoms in the batch and `M` the number of neighbors per atom.

        Args:
            atom_in_fea (torch.Tensor): shape (N, atom_fea_len), atom features before the convolution.
            nbr_fea (torch.Tensor): shape (N, M, nbr_fea_len), bond features of each atom's neighbors.
            nbr_fea_idx (torch.LongTensor): shape (N, M), indices of each atom's neighbors.

        Returns:
            torch.Tensor: shape (N, atom_fea_len), atom features after the convolution.
        """
        # Project each atom once, then gather its contribution to each bond.
        w_self, w_nbr, w_bond = self.fc_full.weight.split(
            [self.atom_fea_len, self.atom_fea_len, self.nbr_fea_len], dim=1
        )
        # Project neighbors first to preserve v1.0.1 gradient accumulation order.
        neighbor = F.linear(atom_in_fea, w_nbr).index_select(0, nbr_fea_idx.flatten())
        center = F.linear(atom_in_fea, w_self, self.fc_full.bias)
        pairs = center[:, None] + neighbor.view(*nbr_fea_idx.shape, -1)
        pairs = pairs + F.linear(nbr_fea, w_bond)
        pairs = self.bn1(pairs.flatten(0, 1)).view_as(pairs)
        gate, core = pairs.chunk(2, dim=-1)
        messages = torch.sigmoid(gate) * self.softplus(core)
        return self.softplus(atom_in_fea + self.bn2(messages.sum(dim=1)))


class CrystalGraphConvNet(nn.Module):
    """
    Crystal graph convolutional neural network for predicting a material property.

    Args:
        orig_atom_fea_len (int): Number of atom features in the input.
        nbr_fea_len (int): Number of bond features.
        atom_fea_len (int): Number of hidden atom features in the convolutional layers.
        n_conv (int): Number of convolutional layers.
        h_fea_len (int): Number of hidden features after pooling.
        n_h (int): Number of hidden layers after pooling.
    """

    def __init__(
        self,
        orig_atom_fea_len: int,
        nbr_fea_len: int,
        atom_fea_len: int = 64,
        n_conv: int = 3,
        h_fea_len: int = 128,
        n_h: int = 1,
    ) -> None:
        super().__init__()
        self.embedding = nn.Linear(orig_atom_fea_len, atom_fea_len)
        self.convs = nn.ModuleList(
            [ConvLayer(atom_fea_len, nbr_fea_len) for _ in range(n_conv)]
        )
        self.conv_to_fc = nn.Linear(atom_fea_len, h_fea_len)
        self.fcs = nn.ModuleList(
            [nn.Linear(h_fea_len, h_fea_len) for _ in range(n_h - 1)]
        )
        self.fc_out = nn.Linear(h_fea_len, 1)
        self.softplus = nn.Softplus()

    def forward(
        self,
        atom_fea: torch.Tensor,
        nbr_fea: torch.Tensor,
        nbr_fea_idx: torch.Tensor,
        crystal_atom_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        `N` is the number of atoms in the batch, `M` the number of neighbors per atom
        and `B` the number of crystals.

        Args:
            atom_fea (torch.Tensor): shape (N, orig_atom_fea_len), atom features from the atom type.
            nbr_fea (torch.Tensor): shape (N, M, nbr_fea_len), bond features of each atom's neighbors.
            nbr_fea_idx (torch.LongTensor): shape (N, M), indices of each atom's neighbors.
            crystal_atom_idx (torch.LongTensor): shape (N,), the crystal of each atom, sorted ascending.

        Returns:
            out (torch.Tensor): shape (B, 1), the predicted property.
            crys_fea (torch.Tensor): shape (B, atom_fea_len), the mean atom features of each crystal after the convolutions.
        """
        atom_fea = self.embedding(atom_fea)
        for conv in self.convs:
            atom_fea = conv(atom_fea, nbr_fea, nbr_fea_idx)
        crys_fea = self.pooling(atom_fea, crystal_atom_idx)
        h_fea = self.softplus(self.conv_to_fc(self.softplus(crys_fea)))
        for fc in self.fcs:
            h_fea = self.softplus(fc(h_fea))
        return self.fc_out(h_fea), crys_fea

    def pooling(
        self, atom_fea: torch.Tensor, crystal_atom_idx: torch.Tensor
    ) -> torch.Tensor:
        """
        Mean-pool atom features into crystal features.

        Args:
            atom_fea (torch.Tensor): shape (N, atom_fea_len), the atom embeddings of the batch.
            crystal_atom_idx (torch.LongTensor): shape (N,), the crystal of each atom, sorted ascending.

        Returns:
            torch.Tensor: shape (B, atom_fea_len), the mean embedding of each crystal.
        """
        n_crystals = int(crystal_atom_idx[-1]) + 1
        index = crystal_atom_idx.unsqueeze(1).expand(-1, atom_fea.shape[1])
        return atom_fea.new_zeros(n_crystals, atom_fea.shape[1]).scatter_reduce_(
            0, index, atom_fea, reduce="mean", include_self=False
        )
