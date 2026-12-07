.. _serial:

=============
Serialization
=============
.. currentmodule:: qlib

Introduction
============
``Qlib`` supports dumping the state of ``DataHandler``, ``DataSet``, ``Processor`` and ``Model``, etc. into a disk and reloading them.

Serializable Class
==================

``Qlib`` provides a base class ``qlib.utils.serial.Serializable``, whose state can be dumped into or loaded from disk in `pickle` format.
When users dump the state of a ``Serializable`` instance, the attributes of the instance whose name **does not** start with `_` will be saved on the disk.
However, users can use ``config`` method or override ``default_dump_all`` attribute to prevent this feature.

Users can also override ``pickle_backend`` attribute to choose a pickle backend. The supported value is "pickle" (default and common) and "dill" (dump more things such as function, more information in `here <https://pypi.org/project/dill/>`_).

Loading and trust boundaries
============================

.. warning::

    ``Serializable.load(path)`` and ``Serializable.load(path, safe=False)`` use
    the selected pickle/dill backend without restricting code execution. Treat
    these files as executable Python code: load them only when their source
    and storage are independently trusted. A successful result type check
    occurs after deserialization and does not make the file safe.
    Recorder/workflow ``trusted`` settings do not authorize or protect this API.
    See :ref:`artifact_loading_migration` for the separate recorder policy.

To opt in to Qlib's existing restricted pickle loader, use the keyword-only
``safe=True`` argument:

.. code-block:: Python

    from qlib.data.dataset.handler import DataHandler

    handler = DataHandler.load("handler.pkl", safe=True)

The root class and every global referenced by nested state must be on the
allowlist in ``qlib.utils.pickle_utils``. Calling a subclass's ``load`` method
does not authorize that class automatically. This works only for supported
pickle objects, not arbitrary models, processors or custom ``Serializable``
subclasses. A forbidden global raises ``pickle.UnpicklingError``; there is no
fallback to unrestricted loading. Do not retry with ``safe=False`` merely to
silence this error.

``safe=True`` requires ``pickle_backend = "pickle"``. Selecting ``dill`` raises
``ValueError`` before opening the file. The default remains ``safe=False`` for
compatibility with existing custom classes and dill files; existing callers do
not become restricted automatically. Other public artifact APIs retain their
separate ``trusted`` argument.

Restricted loading is defense in depth, not a sandbox or protection against
resource exhaustion. Keep the local Python environment and allowlisted
implementations trusted. Adding classes through ``add_safe_class`` extends the
trust boundary and requires reviewing their reconstruction and state-loading
behavior; never allow a class solely because an input file requests it.

Example
=======
``Qlib``'s serializable class includes  ``DataHandler``, ``DataSet``, ``Processor`` and ``Model``, etc., which are subclass of  ``qlib.utils.serial.Serializable``.
Specifically, ``qlib.data.dataset.DatasetH`` is one of them. Users can serialize ``DatasetH`` as follows.

.. warning::

    The direct local ``pickle.load`` below can execute code and must only read a
    file from an independently trusted source and store. Recorder/workflow
    ``trusted`` settings do not authorize or protect this API. For the separate
    recorder loading policy and upgrade steps, see :ref:`artifact_loading_migration`.

.. code-block:: Python

    ##=============dump dataset=============
    dataset.to_pickle(path="dataset.pkl") # dataset is an instance of qlib.data.dataset.DatasetH

    ##=============reload dataset=============
    with open("dataset.pkl", "rb") as file_dataset:
        dataset = pickle.load(file_dataset)

.. note::
    Only state of ``DatasetH`` should be saved on the disk, such as some `mean` and `variance` used for data normalization, etc.

    After reloading the ``DatasetH``, users need to reinitialize it. It means that users can reset some states of ``DatasetH`` or ``QlibDataHandler`` such as `instruments`, `start_time`, `end_time` and `segments`, etc.,  and generate new data according to the states (data is not state and should not be saved on the disk).

A more detailed example is in this `link <https://github.com/microsoft/qlib/tree/main/examples/highfreq>`_.


API
===
Please refer to `Serializable API <../reference/api.html#module-qlib.utils.serial.Serializable>`_.
