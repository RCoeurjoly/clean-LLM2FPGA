set_property -dict {PACKAGE_PIN AA28 IOSTANDARD LVCMOS18} [get_ports clk]
create_clock -period 20.000 [get_ports clk]
create_clock -period 100.000 [get_nets accelerator_clk]

set_property -dict {PACKAGE_PIN P30 IOSTANDARD LVCMOS18} [get_ports {led[0]}]
set_property -dict {PACKAGE_PIN M30 IOSTANDARD LVCMOS18} [get_ports {led[1]}]
set_property -dict {PACKAGE_PIN N30 IOSTANDARD LVCMOS18} [get_ports {led[2]}]
