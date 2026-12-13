# Progressive Transfer

Planar labels introduce appearance features. In the second stage B,K,Y,X becomes B,1,K,Y,X. Neighbor slices participate in depth convolutions before extracting the middle prediction. This preserves explicit spatial order. Matched slabs expose that computation to volume crops before full 3D supervision.

Use `mapping(target, source_state)` from coalseg3d.transfer. Remove the core prefix and plane segment when matching planar keys. Equal shapes copy directly. Compatible 4D kernels enter the central plane of zero-initialized 5D kernels. Other parameters keep their constructor initialization. Traversing shared skip blocks again decomposes depth operations into dense channel mixing with default Conv3d initialization and depthwise filters initialized to [0,1,0]. Avoid deduplicating that traversal. Alias conflicts fail strict loading.

The first transfer has 35 center-plane, 57 copy and 56 retained-initialization entries. Inherited elements represent 90.348498% of state elements, counting alias entries and counting the destination size of mapped tensors. This differs from a unique trainable parameter fraction. For slab and 3D call with explicit=True to copy all 148 entries. Use each preceding last.pt on your own data. Check transfer.json for shapes and actions.
