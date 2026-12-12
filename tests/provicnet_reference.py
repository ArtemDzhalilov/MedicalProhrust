"""Reference methods copied from pimed/ProViCNet (MIT), copyright 2025 pimed.
Revision 1b016ac90e4eb57f34114b33914f21ff079894f9, ProViCNet_contrastive.
Only class context/formatting changed; see models/licenses/ProViCNet-MIT.txt.
"""

import torch


class PositionReference:
    def prepare_tokens_with_axispos(
        self, x, pos, modal=None
    ):  # pos should be (axis_pos, axis_max), shape: [batch_size, 2]
        B, nc, w, h = x.shape
        x = self.backbone.patch_embed(x)
        x = torch.cat((self.backbone.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = x + self.backbone.interpolate_pos_encoding(x, w, h)

        axis_pos = self.axis_pos(pos[:, 0:1]).unsqueeze(
            1
        )  # [batch, embedding] -> [batch, 1, embedding]
        axis_max = self.axis_max(pos[:, 1:2]).unsqueeze(
            1
        )  # [batch, embedding] -> [batch, 1, embedding]
        x = torch.cat(
            (
                x[:, :1],  # 1
                self.backbone.register_tokens.expand(x.shape[0], -1, -1),  # 4
                axis_pos,  # 1
                axis_max,  # 1
                x[:, 1:],
            ),
            dim=1,
        )
        return x

    def forward_features_pos(self, x, pos, modal=None):  # pos should be (axis_pos, axis_max)
        if isinstance(x, list):
            # return self.forward_features_list(x, masks)
            raise ValueError("The input data type is incorrect. Tensor type input is required.")

        x = self.prepare_tokens_with_axispos(x, pos)
        for blk in self.backbone.blocks:
            x = blk(x)

        x_norm = self.backbone.norm(x)
        return {
            "x_norm_clstoken": x_norm[:, 0],  # 0
            "x_norm_regtokens": x_norm[:, 1 : self.backbone.num_register_tokens + 1],  # 1:5
            "x_norm_postokens": x_norm[
                :,
                self.backbone.num_register_tokens + 1 : self.backbone.num_register_tokens
                + 1
                + self.additional_layers,
            ],  # 5:8 (cls, regist4, other 3)
            "x_norm_patchtokens": x_norm[
                :, self.backbone.num_register_tokens + 1 + self.additional_layers :
            ],
            "x_prenorm": x,
        }
